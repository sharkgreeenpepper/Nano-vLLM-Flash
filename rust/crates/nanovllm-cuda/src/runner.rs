use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;

use nanovllm_core::config::Config;
use nanovllm_core::engine::ModelRunner;
use nanovllm_core::ipc::{ShmChannel, TpBatchPayload, TpCommandKind};
use nanovllm_core::loader::WeightLoadReport;
use nanovllm_core::sampling_params::SamplingParams;
use nanovllm_core::sequence::Sequence;

use crate::ffi::{
    check, nv_copy_2d_i32, nv_device_synchronize, nv_fill_i32, nv_mem_get_info, nv_sample_bf16,
    nv_set_device, CublasLt, CudaGraph, CudaStream, DeviceBuf, NcclComm, PinnedBuf,
};
use crate::model::{AttentionContext, KvCache, QwenModel, BF16_BYTES};

const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB

struct GraphState {
    graph_bs: Vec<usize>,
    graphs: BTreeMap<usize, CudaGraph>,
    max_num_blocks: usize,
    input_ids: DeviceBuf,
    positions: DeviceBuf,
    slot_mapping: DeviceBuf,
    context_lens: DeviceBuf,
    block_tables: DeviceBuf,
    outputs: DeviceBuf,
}

/// Reusable page-locked host + device metadata buffers (zero heap/CUDA allocs per step).
struct MetadataBuffers {
    h_input_ids: PinnedBuf<i64>,
    h_positions: PinnedBuf<i64>,
    h_slot_mapping: PinnedBuf<i32>,
    h_cu_seqlens_q: PinnedBuf<i32>,
    h_cu_seqlens_k: PinnedBuf<i32>,
    h_context_lens: PinnedBuf<i32>,
    h_block_tables: PinnedBuf<i32>,
    h_temperatures: PinnedBuf<f32>,
    h_sampled: PinnedBuf<i32>,

    d_input_ids: DeviceBuf,
    d_positions: DeviceBuf,
    d_slot_mapping: DeviceBuf,
    d_cu_seqlens_q: DeviceBuf,
    d_cu_seqlens_k: DeviceBuf,
    d_context_lens: DeviceBuf,
    d_block_tables: DeviceBuf,
    d_temperatures: DeviceBuf,
    d_sampled: DeviceBuf,
    d_prefill_out: DeviceBuf,
}

pub struct CudaModelRunner {
    pub config: Config,
    pub rank: usize,
    pub world_size: usize,
    pub block_size: usize,
    pub weight_load_report: WeightLoadReport,
    // Field declaration order defines Rust's Drop order:
    // destroy CUDA graphs and pinned/device metadata buffers BEFORE kv_cache/model,
    // and destroy those BEFORE nccl/cublas/stream, keeping shm last.
    graph_state: Option<GraphState>,
    meta: MetadataBuffers,
    kv_cache: KvCache,
    model: QwenModel,
    nccl: Option<NcclComm>,
    cublas: CublasLt,
    stream: CudaStream,
    shm: Option<ShmChannel>,
    step_counter: u64,
    exited: bool,
}

impl CudaModelRunner {
    /// Initialize GPU runner on `rank`. Updates `config.num_kvcache_blocks` when set to `-1`.
    pub fn new(
        config: &mut Config,
        rank: usize,
        nccl_unique_id: Option<&[u8; 128]>,
        shm: Option<ShmChannel>,
    ) -> Result<Self> {
        let world_size = config.tensor_parallel_size;
        check(unsafe { nv_set_device(rank as i32) }, "nv_set_device")?;

        let stream = CudaStream::new()?;
        let cublas = CublasLt::new(CUBLAS_WORKSPACE_BYTES)?;

        let nccl = if world_size > 1 {
            let uid = nccl_unique_id.expect("TP > 1 requires nccl_unique_id");
            Some(NcclComm::init_rank(world_size, uid, rank)?)
        } else {
            None
        };

        let max_tokens = config.max_num_batched_tokens.max(config.max_num_seqs);
        let max_seqs = config.max_num_seqs;
        let max_num_blocks_per_seq = config.max_model_len.div_ceil(config.kvcache_block_size);

        let (model, weight_load_report) = QwenModel::load(
            &config.model,
            config.hf_config.clone(),
            rank,
            world_size,
            max_tokens,
            max_seqs,
            &stream,
        )?;

        let mut meta = MetadataBuffers {
            h_input_ids: PinnedBuf::alloc(max_tokens)?,
            h_positions: PinnedBuf::alloc(max_tokens)?,
            h_slot_mapping: PinnedBuf::alloc(max_tokens)?,
            h_cu_seqlens_q: PinnedBuf::alloc(max_seqs + 1)?,
            h_cu_seqlens_k: PinnedBuf::alloc(max_seqs + 1)?,
            h_context_lens: PinnedBuf::alloc(max_seqs)?,
            h_block_tables: PinnedBuf::alloc(max_seqs * max_num_blocks_per_seq)?,
            h_temperatures: PinnedBuf::alloc(max_seqs)?,
            h_sampled: PinnedBuf::alloc(max_seqs)?,

            d_input_ids: DeviceBuf::alloc(max_tokens * 8)?,
            d_positions: DeviceBuf::alloc(max_tokens * 8)?,
            d_slot_mapping: DeviceBuf::alloc(max_tokens * 4)?,
            d_cu_seqlens_q: DeviceBuf::alloc((max_seqs + 1) * 4)?,
            d_cu_seqlens_k: DeviceBuf::alloc((max_seqs + 1) * 4)?,
            d_context_lens: DeviceBuf::alloc(max_seqs * 4)?,
            d_block_tables: DeviceBuf::alloc(max_seqs * max_num_blocks_per_seq * 4)?,
            d_temperatures: DeviceBuf::alloc(max_seqs * 4)?,
            d_sampled: DeviceBuf::alloc(max_seqs * 4)?,
            d_prefill_out: DeviceBuf::alloc(max_tokens * config.hf_config.hidden_size * BF16_BYTES)?,
        };

        // Warmup backbone before querying remaining VRAM for KV cache
        {
            let seq_len = config.max_num_batched_tokens.min(config.max_model_len);
            let num_seqs = (config.max_num_batched_tokens / seq_len).min(config.max_num_seqs);
            let mut warmup_seqs: Vec<Sequence> = (0..num_seqs)
                .map(|_| {
                    let mut s =
                        Sequence::new(vec![0u32; seq_len], SamplingParams::default(), config.kvcache_block_size);
                    s.num_scheduled_tokens = seq_len;
                    s
                })
                .collect();
            let refs: Vec<&Sequence> = warmup_seqs.iter().collect();
            Self::run_warmup_prefill(&model, &mut meta, &refs, &cublas, nccl.as_ref(), &stream)?;
            stream.synchronize()?;
            warmup_seqs.clear();
        }

        // Allocate KV cache from available VRAM
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        check(
            unsafe { nv_mem_get_info(&mut free_bytes, &mut total_bytes) },
            "nv_mem_get_info",
        )?;
        let used_bytes = total_bytes.saturating_sub(free_bytes);
        let head_dim = config.hf_config.resolved_head_dim();
        let num_kv_heads = config.hf_config.num_key_value_heads / world_size;
        let block_bytes = 2
            * config.hf_config.num_hidden_layers
            * config.kvcache_block_size
            * num_kv_heads
            * head_dim
            * BF16_BYTES;
        let budget_bytes = ((total_bytes as f64) * config.gpu_memory_utilization) as usize;
        // Reserve a small cushion for CUDA Graph pools & driver workspace (~128 MiB)
        let cushion = 128 * 1024 * 1024usize;
        let available_bytes = budget_bytes.saturating_sub(used_bytes.saturating_add(cushion));
        let mut available_blocks = available_bytes / block_bytes;

        // Synchronize minimum KV cache capacity across all TP ranks so every rank allocates
        // an identical number of KV blocks and agrees on OOM errors without deadlocking.
        if let Some(ref comm) = nccl {
            let mut h_cap = PinnedBuf::<i64>::alloc(1)?;
            h_cap.as_mut_slice()[0] = available_blocks as i64;
            let d_cap = DeviceBuf::alloc(std::mem::size_of::<i64>())?;
            unsafe {
                h_cap.copy_to_device_async(1, &d_cap, &stream)?;
                comm.all_reduce_min_i64(d_cap.as_mut_ptr::<i64>(), 1, &stream)?;
                h_cap.copy_from_device_async(1, &d_cap, &stream)?;
            }
            stream.synchronize()?;
            available_blocks = h_cap.as_slice()[0].max(0) as usize;
        }

        if config.num_kvcache_blocks == -1 {
            config.num_kvcache_blocks = available_blocks as isize;
        } else if (config.num_kvcache_blocks as usize) > available_blocks {
            bail!(
                "Requested KV block cap ({}) exceeds available memory budget ({available_blocks} blocks)",
                config.num_kvcache_blocks
            );
        }
        if config.num_kvcache_blocks <= 0 {
            bail!(
                "No KV blocks fit in available memory budget (free={} MiB, total={} MiB, block={} KiB)",
                free_bytes / (1024 * 1024),
                total_bytes / (1024 * 1024),
                block_bytes / 1024
            );
        }

        let kv_cache = KvCache::alloc(
            config.hf_config.num_hidden_layers,
            config.num_kvcache_blocks as usize,
            config.kvcache_block_size,
            num_kv_heads,
            head_dim,
        )?;

        let graph_state = if !config.enforce_eager {
            Some(Self::capture_cudagraphs(
                config,
                &model,
                &kv_cache,
                &cublas,
                nccl.as_ref(),
                &stream,
            )?)
        } else {
            None
        };

        Ok(Self {
            block_size: config.kvcache_block_size,
            config: config.clone(),
            rank,
            world_size,
            weight_load_report,
            graph_state,
            meta,
            kv_cache,
            model,
            nccl,
            cublas,
            stream,
            shm,
            step_counter: 0,
            exited: false,
        })
    }

    pub fn unlink_shm_early(&mut self) {
        if let Some(ref mut shm) = self.shm {
            shm.unlink_now();
        }
    }

    fn run_warmup_prefill(
        model: &QwenModel,
        meta: &mut MetadataBuffers,
        seqs: &[&Sequence],
        cublas: &CublasLt,
        nccl: Option<&NcclComm>,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut total_q = 0usize;
        meta.h_cu_seqlens_q.as_mut_slice()[0] = 0;
        meta.h_cu_seqlens_k.as_mut_slice()[0] = 0;
        for (i, s) in seqs.iter().enumerate() {
            total_q += s.num_scheduled_tokens;
            meta.h_cu_seqlens_q.as_mut_slice()[i + 1] = total_q as i32;
            meta.h_cu_seqlens_k.as_mut_slice()[i + 1] = total_q as i32;
        }
        meta.d_input_ids.memset_async(0, stream)?;
        meta.d_positions.memset_async(0, stream)?;
        // SAFETY: `meta.h_cu_seqlens_{q,k}` are persistent pinned buffers that outlive the
        // caller's `stream.synchronize()`.
        unsafe {
            meta.h_cu_seqlens_q
                .copy_to_device_async(seqs.len() + 1, &meta.d_cu_seqlens_q, stream)?;
            meta.h_cu_seqlens_k
                .copy_to_device_async(seqs.len() + 1, &meta.d_cu_seqlens_k, stream)?;
        }

        let ctx = AttentionContext {
            is_prefill: true,
            num_seqs: seqs.len(),
            num_tokens: total_q,
            max_blocks_per_seq: 0,
            block_size: 256,
            slot_mapping: ptr::null(),
            cu_seqlens_q: meta.d_cu_seqlens_q.as_ptr::<i32>(),
            cu_seqlens_k: meta.d_cu_seqlens_k.as_ptr::<i32>(),
            context_lens: ptr::null(),
            block_tables: ptr::null(),
            kv_cache: None,
        };
        model.forward_backbone(
            meta.d_input_ids.as_ptr::<i64>(),
            meta.d_positions.as_ptr::<i64>(),
            &ctx,
            meta.d_prefill_out.ptr(),
            cublas,
            nccl,
            stream,
        )?;
        let _ = model.compute_logits(
            meta.d_prefill_out.ptr(),
            true,
            seqs.len(),
            meta.d_cu_seqlens_q.as_ptr::<i32>(),
            cublas,
            nccl,
            stream,
        )?;
        Ok(())
    }

    fn capture_cudagraphs(
        config: &Config,
        model: &QwenModel,
        kv_cache: &KvCache,
        cublas: &CublasLt,
        nccl: Option<&NcclComm>,
        stream: &CudaStream,
    ) -> Result<GraphState> {
        let max_bs = config.max_num_seqs.min(512);
        let max_num_blocks = config.max_model_len.div_ceil(config.kvcache_block_size);
        let h = config.hf_config.hidden_size;

        let input_ids = DeviceBuf::zeroed(max_bs * 8, stream)?;
        let positions = DeviceBuf::zeroed(max_bs * 8, stream)?;
        let slot_mapping = DeviceBuf::alloc(max_bs * 4)?;
        check(
            unsafe { nv_fill_i32(slot_mapping.as_mut_ptr::<i32>(), -1, max_bs as i32, stream.raw()) },
            "fill graph slot_mapping",
        )?;
        let context_lens = DeviceBuf::zeroed(max_bs * 4, stream)?;
        let block_tables = DeviceBuf::zeroed(max_bs * max_num_blocks * 4, stream)?;
        let outputs = DeviceBuf::zeroed(max_bs * h * BF16_BYTES, stream)?;

        let mut bs_set = BTreeSet::new();
        for b in [1usize, 2, 4, 8] {
            if b <= max_bs {
                bs_set.insert(b);
            }
        }
        let mut b = 16usize;
        while b <= max_bs {
            bs_set.insert(b);
            b += 16;
        }
        bs_set.insert(max_bs);
        let graph_bs: Vec<usize> = bs_set.into_iter().collect();

        let mut graphs = BTreeMap::new();
        for &bs in graph_bs.iter().rev() {
            let ctx = AttentionContext {
                is_prefill: false,
                num_seqs: bs,
                num_tokens: bs,
                max_blocks_per_seq: max_num_blocks,
                block_size: config.kvcache_block_size,
                slot_mapping: slot_mapping.as_ptr::<i32>(),
                cu_seqlens_q: ptr::null(),
                cu_seqlens_k: ptr::null(),
                context_lens: context_lens.as_ptr::<i32>(),
                block_tables: block_tables.as_ptr::<i32>(),
                kv_cache: Some(kv_cache),
            };
            // Warmup outside capture
            model.forward_backbone(
                input_ids.as_ptr::<i64>(),
                positions.as_ptr::<i64>(),
                &ctx,
                outputs.ptr(),
                cublas,
                nccl,
                stream,
            )?;
            stream.synchronize()?;

            let g = CudaGraph::capture(stream, || {
                model.forward_backbone(
                    input_ids.as_ptr::<i64>(),
                    positions.as_ptr::<i64>(),
                    &ctx,
                    outputs.ptr(),
                    cublas,
                    nccl,
                    stream,
                )
            })?;
            stream.synchronize()?;
            graphs.insert(bs, g);
        }

        Ok(GraphState {
            graph_bs,
            graphs,
            max_num_blocks,
            input_ids,
            positions,
            slot_mapping,
            context_lens,
            block_tables,
            outputs,
        })
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_cache.k_cache.bytes() + self.kv_cache.v_cache.bytes()
    }

    pub fn parameter_bytes(&self) -> usize {
        self.model.weights.parameter_bytes
    }

    fn execute_payload(&mut self, payload: &TpBatchPayload, temperatures: Option<&[f32]>) -> Result<Vec<u32>> {
        let is_prefill = payload.kind == TpCommandKind::RunPrefill;
        let num_seqs = payload.num_seqs as usize;
        let num_tokens = payload.num_tokens as usize;
        let max_blocks = payload.max_blocks_per_seq as usize;

        // Stage inputs into reusable pinned memory & async H2D
        self.meta.h_input_ids.as_mut_slice()[..num_tokens].copy_from_slice(&payload.input_ids);
        self.meta.h_positions.as_mut_slice()[..num_tokens].copy_from_slice(&payload.positions);
        self.meta.h_slot_mapping.as_mut_slice()[..num_tokens].copy_from_slice(&payload.slot_mapping);

        let use_graph = !is_prefill && self.graph_state.is_some() && num_tokens <= 512;

        if is_prefill {
            self.meta.h_cu_seqlens_q.as_mut_slice()[..=num_seqs]
                .copy_from_slice(&payload.cu_seqlens_q);
            self.meta.h_cu_seqlens_k.as_mut_slice()[..=num_seqs]
                .copy_from_slice(&payload.cu_seqlens_k);

            unsafe {
                self.meta
                    .h_input_ids
                    .copy_to_device_async(num_tokens, &self.meta.d_input_ids, &self.stream)?;
                self.meta
                    .h_positions
                    .copy_to_device_async(num_tokens, &self.meta.d_positions, &self.stream)?;
                self.meta
                    .h_slot_mapping
                    .copy_to_device_async(num_tokens, &self.meta.d_slot_mapping, &self.stream)?;
                self.meta
                    .h_cu_seqlens_q
                    .copy_to_device_async(num_seqs + 1, &self.meta.d_cu_seqlens_q, &self.stream)?;
                self.meta
                    .h_cu_seqlens_k
                    .copy_to_device_async(num_seqs + 1, &self.meta.d_cu_seqlens_k, &self.stream)?;
            }

            let bt_ptr = if !payload.block_tables.is_empty() {
                let bt_len = payload.block_tables.len();
                self.meta.h_block_tables.as_mut_slice()[..bt_len]
                    .copy_from_slice(&payload.block_tables);
                unsafe {
                    self.meta.h_block_tables.copy_to_device_async(
                        bt_len,
                        &self.meta.d_block_tables,
                        &self.stream,
                    )?;
                }
                self.meta.d_block_tables.as_ptr::<i32>()
            } else {
                ptr::null()
            };

            let ctx = AttentionContext {
                is_prefill: true,
                num_seqs,
                num_tokens,
                max_blocks_per_seq: max_blocks,
                block_size: self.block_size,
                slot_mapping: self.meta.d_slot_mapping.as_ptr::<i32>(),
                cu_seqlens_q: self.meta.d_cu_seqlens_q.as_ptr::<i32>(),
                cu_seqlens_k: self.meta.d_cu_seqlens_k.as_ptr::<i32>(),
                context_lens: ptr::null(),
                block_tables: bt_ptr,
                kv_cache: Some(&self.kv_cache),
            };
            self.model.forward_backbone(
                self.meta.d_input_ids.as_ptr::<i64>(),
                self.meta.d_positions.as_ptr::<i64>(),
                &ctx,
                self.meta.d_prefill_out.ptr(),
                &self.cublas,
                self.nccl.as_ref(),
                &self.stream,
            )?;
        } else if use_graph {
            let gs = self.graph_state.as_ref().unwrap();
            let cap_bs = *gs.graph_bs.iter().find(|&&x| x >= num_tokens).unwrap();

            self.meta.h_context_lens.as_mut_slice()[..num_seqs]
                .copy_from_slice(&payload.context_lens);
            let bt_len = payload.block_tables.len();
            self.meta.h_block_tables.as_mut_slice()[..bt_len].copy_from_slice(&payload.block_tables);

            // Reset padded entries to safe sentinel values (-1 slot, 0 context_len)
            check(
                unsafe {
                    nv_fill_i32(
                        gs.slot_mapping.as_mut_ptr::<i32>(),
                        -1,
                        cap_bs as i32,
                        self.stream.raw(),
                    )
                },
                "reset graph slot_mapping",
            )?;
            check(
                unsafe {
                    nv_fill_i32(
                        gs.context_lens.as_mut_ptr::<i32>(),
                        0,
                        cap_bs as i32,
                        self.stream.raw(),
                    )
                },
                "reset graph context_lens",
            )?;

            unsafe {
                self.meta
                    .h_input_ids
                    .copy_to_device_async(num_tokens, &gs.input_ids, &self.stream)?;
                self.meta
                    .h_positions
                    .copy_to_device_async(num_tokens, &gs.positions, &self.stream)?;
                self.meta
                    .h_slot_mapping
                    .copy_to_device_async(num_tokens, &gs.slot_mapping, &self.stream)?;
                self.meta
                    .h_context_lens
                    .copy_to_device_async(num_seqs, &gs.context_lens, &self.stream)?;
                self.meta.h_block_tables.copy_to_device_async(
                    bt_len,
                    &self.meta.d_block_tables,
                    &self.stream,
                )?;
            }
            check(
                unsafe {
                    nv_copy_2d_i32(
                        gs.block_tables.as_mut_ptr::<i32>(),
                        gs.max_num_blocks as i32,
                        self.meta.d_block_tables.as_ptr::<i32>(),
                        max_blocks as i32,
                        num_seqs as i32,
                        max_blocks as i32,
                        self.stream.raw(),
                    )
                },
                "copy graph block_tables",
            )?;

            gs.graphs[&cap_bs].launch(&self.stream)?;
        } else {
            // Eager decode
            self.meta.h_context_lens.as_mut_slice()[..num_seqs]
                .copy_from_slice(&payload.context_lens);
            let bt_len = payload.block_tables.len();
            self.meta.h_block_tables.as_mut_slice()[..bt_len].copy_from_slice(&payload.block_tables);

            unsafe {
                self.meta
                    .h_input_ids
                    .copy_to_device_async(num_tokens, &self.meta.d_input_ids, &self.stream)?;
                self.meta
                    .h_positions
                    .copy_to_device_async(num_tokens, &self.meta.d_positions, &self.stream)?;
                self.meta
                    .h_slot_mapping
                    .copy_to_device_async(num_tokens, &self.meta.d_slot_mapping, &self.stream)?;
                self.meta
                    .h_context_lens
                    .copy_to_device_async(num_seqs, &self.meta.d_context_lens, &self.stream)?;
                self.meta.h_block_tables.copy_to_device_async(
                    bt_len,
                    &self.meta.d_block_tables,
                    &self.stream,
                )?;
            }

            let ctx = AttentionContext {
                is_prefill: false,
                num_seqs,
                num_tokens,
                max_blocks_per_seq: max_blocks,
                block_size: self.block_size,
                slot_mapping: self.meta.d_slot_mapping.as_ptr::<i32>(),
                cu_seqlens_q: ptr::null(),
                cu_seqlens_k: ptr::null(),
                context_lens: self.meta.d_context_lens.as_ptr::<i32>(),
                block_tables: self.meta.d_block_tables.as_ptr::<i32>(),
                kv_cache: Some(&self.kv_cache),
            };
            self.model.forward_backbone(
                self.meta.d_input_ids.as_ptr::<i64>(),
                self.meta.d_positions.as_ptr::<i64>(),
                &ctx,
                self.meta.d_prefill_out.ptr(),
                &self.cublas,
                self.nccl.as_ref(),
                &self.stream,
            )?;
        }

        let hidden_ptr = if use_graph {
            self.graph_state.as_ref().unwrap().outputs.ptr() as *const c_void
        } else {
            self.meta.d_prefill_out.ptr() as *const c_void
        };

        let logits_ptr = self.model.compute_logits(
            hidden_ptr,
            is_prefill,
            num_seqs,
            self.meta.d_cu_seqlens_q.as_ptr::<i32>(),
            &self.cublas,
            self.nccl.as_ref(),
            &self.stream,
        )?;

        if self.rank == 0 {
            let temp_ptr = match temperatures {
                Some(temps) => {
                    self.meta.h_temperatures.as_mut_slice()[..num_seqs].copy_from_slice(temps);
                    unsafe {
                        self.meta.h_temperatures.copy_to_device_async(
                            num_seqs,
                            &self.meta.d_temperatures,
                            &self.stream,
                        )?;
                    }
                    self.meta.d_temperatures.as_ptr::<f32>()
                }
                None => ptr::null(),
            };
            self.step_counter = self.step_counter.wrapping_add(1);
            let seed = 0x517cc1b727220a95u64
                ^ self.step_counter.wrapping_mul(0x9e3779b97f4a7c15);
            check(
                unsafe {
                    nv_sample_bf16(
                        logits_ptr,
                        temp_ptr,
                        self.meta.d_sampled.as_mut_ptr::<i32>(),
                        num_seqs as i32,
                        self.config.hf_config.vocab_size as i32,
                        seed,
                        self.stream.raw(),
                    )
                },
                "nv_sample_bf16",
            )?;
            unsafe {
                self.meta
                    .h_sampled
                    .copy_from_device_async(num_seqs, &self.meta.d_sampled, &self.stream)?;
            }
            self.stream.synchronize()?;
            let out: Vec<u32> = self.meta.h_sampled.as_slice()[..num_seqs]
                .iter()
                .map(|&v| v as u32)
                .collect();
            Ok(out)
        } else {
            self.stream.synchronize()?;
            Ok(Vec::new())
        }
    }

    fn build_payload(&self, seqs: &[&Sequence], is_prefill: bool) -> TpBatchPayload {
        if is_prefill {
            let mut input_ids = Vec::new();
            let mut positions = Vec::new();
            let mut slot_mapping = Vec::new();
            let mut cu_seqlens_q = vec![0i32];
            let mut cu_seqlens_k = vec![0i32];
            let mut max_seqlen_q = 0usize;
            let mut max_seqlen_k = 0usize;

            for seq in seqs {
                let start = seq.num_cached_tokens;
                let seqlen_q = seq.num_scheduled_tokens;
                let end = start + seqlen_q;
                let seqlen_k = end;
                for &t in &seq.token_ids[start..end] {
                    input_ids.push(t as i64);
                }
                for p in start..end {
                    positions.push(p as i64);
                }
                cu_seqlens_q.push(*cu_seqlens_q.last().unwrap() + seqlen_q as i32);
                cu_seqlens_k.push(*cu_seqlens_k.last().unwrap() + seqlen_k as i32);
                max_seqlen_q = max_seqlen_q.max(seqlen_q);
                max_seqlen_k = max_seqlen_k.max(seqlen_k);

                if !seq.block_table.is_empty() {
                    let start_block = start / self.block_size;
                    let end_block = end.div_ceil(self.block_size);
                    for i in start_block..end_block {
                        let mut slot_start = seq.block_table[i] * self.block_size;
                        if i == start_block {
                            slot_start += start % self.block_size;
                        }
                        let slot_end = if i + 1 != end_block {
                            seq.block_table[i] * self.block_size + self.block_size
                        } else {
                            seq.block_table[i] * self.block_size + (end - i * self.block_size)
                        };
                        for slot in slot_start..slot_end {
                            slot_mapping.push(slot as i32);
                        }
                    }
                }
            }

            let has_prefix = *cu_seqlens_k.last().unwrap() > *cu_seqlens_q.last().unwrap();
            let (max_blocks, block_tables) = if has_prefix {
                Self::pack_block_tables(seqs)
            } else {
                (0, Vec::new())
            };

            TpBatchPayload {
                kind: TpCommandKind::RunPrefill,
                num_seqs: seqs.len() as u32,
                num_tokens: input_ids.len() as u32,
                max_seqlen_q: max_seqlen_q as u32,
                max_seqlen_k: max_seqlen_k as u32,
                max_blocks_per_seq: max_blocks as u32,
                input_ids,
                positions,
                slot_mapping,
                cu_seqlens_q,
                cu_seqlens_k,
                context_lens: Vec::new(),
                block_tables,
            }
        } else {
            let mut input_ids = Vec::with_capacity(seqs.len());
            let mut positions = Vec::with_capacity(seqs.len());
            let mut slot_mapping = Vec::with_capacity(seqs.len());
            let mut context_lens = Vec::with_capacity(seqs.len());
            for seq in seqs {
                input_ids.push(seq.last_token as i64);
                positions.push((seq.len() - 1) as i64);
                context_lens.push(seq.len() as i32);
                let slot = (*seq.block_table.last().unwrap()) * self.block_size
                    + seq.last_block_num_tokens()
                    - 1;
                slot_mapping.push(slot as i32);
            }
            let (max_blocks, block_tables) = Self::pack_block_tables(seqs);
            TpBatchPayload {
                kind: TpCommandKind::RunDecode,
                num_seqs: seqs.len() as u32,
                num_tokens: seqs.len() as u32,
                max_seqlen_q: 1,
                max_seqlen_k: 0,
                max_blocks_per_seq: max_blocks as u32,
                input_ids,
                positions,
                slot_mapping,
                cu_seqlens_q: Vec::new(),
                cu_seqlens_k: Vec::new(),
                context_lens,
                block_tables,
            }
        }
    }

    fn pack_block_tables(seqs: &[&Sequence]) -> (usize, Vec<i32>) {
        let max_len = seqs.iter().map(|s| s.block_table.len()).max().unwrap_or(0);
        let mut flat = Vec::with_capacity(seqs.len() * max_len);
        for seq in seqs {
            for &b in &seq.block_table {
                flat.push(b as i32);
            }
            for _ in seq.block_table.len()..max_len {
                flat.push(-1);
            }
        }
        (max_len, flat)
    }

    /// Run TP worker loop for ranks `1..world_size` until Rank 0 sends `TpCommandKind::Exit`.
    pub fn run_tp_worker_loop(&mut self, expected_parent_pid: Option<u32>) -> Result<()> {
        assert!(self.rank > 0, "run_tp_worker_loop is only for worker ranks");
        let parent_pid = expected_parent_pid.unwrap_or_else(|| unsafe { libc::getppid() as u32 });
        loop {
            let payload = self
                .shm
                .as_mut()
                .expect("Worker missing SHM channel")
                .recv_with_check(|| {
                    let cur_ppid = unsafe { libc::getppid() as u32 };
                    if cur_ppid != parent_pid {
                        bail!("Parent rank 0 process ({parent_pid}) exited unexpectedly");
                    }
                    Ok(())
                })?;
            if payload.kind == TpCommandKind::Exit {
                self.shm.as_ref().unwrap().ack();
                break;
            }
            if let Err(err) = self.execute_payload(&payload, None) {
                if let Some(ref shm) = self.shm {
                    shm.signal_abort();
                }
                return Err(err);
            }
            // Acknowledge AFTER execution completes so Rank 0 observes worker failures/exits
            // before starting the next generation.
            self.shm.as_ref().unwrap().ack();
        }
        self.exit()
    }

    pub fn run_with_peer_check<F>(
        &mut self,
        seqs: &[&Sequence],
        is_prefill: bool,
        check_peers: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut() -> Result<()>,
    {
        let payload = self.build_payload(seqs, is_prefill);
        if self.world_size > 1 && self.rank == 0 {
            if let Some(ref mut shm) = self.shm {
                shm.broadcast_with_check(&payload, check_peers)?;
            }
        }
        let all_greedy = seqs.iter().all(|s| s.temperature == 0.0);
        let temps: Option<Vec<f32>> = if self.rank == 0 && !all_greedy {
            Some(seqs.iter().map(|s| s.temperature).collect())
        } else {
            None
        };
        let res = self.execute_payload(&payload, temps.as_deref());
        if res.is_err() && self.world_size > 1 {
            if let Some(ref shm) = self.shm {
                shm.signal_abort();
            }
        }
        res
    }
}

impl ModelRunner for CudaModelRunner {
    fn run(&mut self, seqs: &[&Sequence], is_prefill: bool) -> Result<Vec<u32>> {
        self.run_with_peer_check(seqs, is_prefill, || Ok(()))
    }

    fn exit(&mut self) -> Result<()> {
        if self.exited {
            return Ok(());
        }
        self.exited = true;
        if self.world_size > 1 && self.rank == 0 {
            if let Some(ref mut shm) = self.shm {
                let _ = shm.broadcast(&TpBatchPayload::exit());
            }
        }
        let _ = self.stream.synchronize();
        self.graph_state.take();
        check(unsafe { nv_device_synchronize() }, "nv_device_synchronize")
    }
}

impl Drop for CudaModelRunner {
    fn drop(&mut self) {
        if !self.exited {
            if self.world_size > 1 {
                if let Some(ref shm) = self.shm {
                    shm.signal_abort();
                }
            }
            let _ = self.stream.synchronize();
            self.graph_state.take();
            let _ = unsafe { nv_device_synchronize() };
            self.exited = true;
        }
    }
}
