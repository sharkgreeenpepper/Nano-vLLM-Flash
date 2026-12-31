use anyhow::{bail, Result};
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;

use nanovllm_core::config::HfConfig;
use nanovllm_core::loader::{load_safetensors_dir, PackedTarget, WeightLoadReport};

use crate::ffi::{
    check, nv_add_rms_norm_bf16, nv_apply_rope_bf16, nv_embedding_bf16,
    nv_gather_last_tokens_bf16, nv_paged_decode_attention_bf16, nv_paged_prefill_attention_bf16,
    nv_rms_norm_bf16, nv_rope_build_cache, nv_silu_and_mul_bf16, nv_split_qkv_bf16,
    nv_store_kvcache_bf16, nv_transpose_gathered_logits_bf16, CublasLt, CudaStream, DeviceBuf,
    NcclComm,
};

pub const BF16_BYTES: usize = 2;

pub struct DecoderLayerWeights {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub qkv_weight: DeviceBuf,            // [(q_dim + 2*kv_dim), hidden_size]
    pub qkv_bias: Option<DeviceBuf>,      // [q_dim + 2*kv_dim]
    pub q_norm: Option<DeviceBuf>,        // [head_dim]
    pub k_norm: Option<DeviceBuf>,        // [head_dim]
    pub o_proj_weight: DeviceBuf,         // [hidden_size, q_dim]
    pub gate_up_weight: DeviceBuf,        // [2 * inter_per_rank, hidden_size]
    pub down_proj_weight: DeviceBuf,      // [hidden_size, inter_per_rank]
}

pub struct QwenModelWeights {
    pub embed_tokens: DeviceBuf,          // [vocab_per_rank, hidden_size]
    pub layers: Vec<DecoderLayerWeights>,
    pub final_norm: DeviceBuf,            // [hidden_size]
    pub lm_head: Option<DeviceBuf>,       // None when tied to embed_tokens
    pub cos_sin_cache: DeviceBuf,         // FP32 [max_position_embeddings, head_dim]
    pub parameter_bytes: usize,
}

/// Pre-allocated activation scratchpad reused across every forward step (zero allocations on hot path).
pub struct ActivationScratch {
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub hidden: DeviceBuf,          // [max_tokens, H]
    pub residual: DeviceBuf,        // [max_tokens, H]
    pub normed: DeviceBuf,          // [max_tokens, H]
    pub qkv: DeviceBuf,             // [max_tokens, q_dim + 2*kv_dim]
    pub q: DeviceBuf,               // [max_tokens, q_dim]
    pub k: DeviceBuf,               // [max_tokens, kv_dim]
    pub v: DeviceBuf,               // [max_tokens, kv_dim]
    pub attn_out: DeviceBuf,        // [max_tokens, q_dim]
    pub gate_up: DeviceBuf,         // [max_tokens, 2 * inter_per_rank]
    pub mlp_mid: DeviceBuf,         // [max_tokens, inter_per_rank]
    pub last_hidden: DeviceBuf,     // [max_seqs, H]
    pub local_logits: DeviceBuf,    // [max_seqs, vocab_per_rank]
    pub gathered_logits: Option<DeviceBuf>, // [world_size * max_seqs * vocab_per_rank]
    pub full_logits: Option<DeviceBuf>,     // [max_seqs, vocab_size]
}

pub struct AttentionContext<'a> {
    pub is_prefill: bool,
    pub num_seqs: usize,
    pub num_tokens: usize,
    pub max_blocks_per_seq: usize,
    pub block_size: usize,
    pub slot_mapping: *const i32,
    pub cu_seqlens_q: *const i32,
    pub cu_seqlens_k: *const i32,
    pub context_lens: *const i32,
    pub block_tables: *const i32, // nullable during warmup or non-cached prefill
    pub kv_cache: Option<&'a KvCache>,
}

pub struct KvCache {
    pub k_cache: DeviceBuf, // [num_layers, num_blocks * block_size, num_kv_heads, head_dim]
    pub v_cache: DeviceBuf,
    pub layer_stride_bytes: usize,
    pub num_blocks: usize,
    pub block_size: usize,
}

impl KvCache {
    pub fn alloc(
        num_layers: usize,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads_per_rank: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let layer_elems = num_blocks * block_size * num_kv_heads_per_rank * head_dim;
        let layer_stride_bytes = layer_elems * BF16_BYTES;
        let total_bytes = num_layers * layer_stride_bytes;
        let k_cache = DeviceBuf::alloc(total_bytes)?;
        let v_cache = DeviceBuf::alloc(total_bytes)?;
        Ok(Self {
            k_cache,
            v_cache,
            layer_stride_bytes,
            num_blocks,
            block_size,
        })
    }

    #[inline]
    pub fn k_layer_ptr(&self, layer_idx: usize) -> *mut c_void {
        self.k_cache.byte_offset(layer_idx * self.layer_stride_bytes)
    }

    #[inline]
    pub fn v_layer_ptr(&self, layer_idx: usize) -> *mut c_void {
        self.v_cache.byte_offset(layer_idx * self.layer_stride_bytes)
    }
}

pub struct QwenModel {
    pub hf: HfConfig,
    pub tp_rank: usize,
    pub tp_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub inter_per_rank: usize,
    pub vocab_per_rank: usize,
    pub vocab_start: usize,
    pub vocab_end: usize,
    pub softmax_scale: f32,
    pub weights: QwenModelWeights,
    pub scratch: ActivationScratch,
}

fn f32_to_bf16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    // Preserve NaN payload cleanly; round-to-nearest-even for finite values.
    if f.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e: u32 = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn convert_to_bf16_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    match view.dtype() {
        Dtype::BF16 => Ok(view.data().to_vec()),
        Dtype::F16 => {
            let src = view.data();
            let count = src.len() / 2;
            let mut out = Vec::with_capacity(count * 2);
            for chunk in src.chunks_exact(2) {
                let h = u16::from_le_bytes([chunk[0], chunk[1]]);
                let bf16 = f32_to_bf16_bits(f16_bits_to_f32(h));
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let src = view.data();
            let count = src.len() / 4;
            let mut out = Vec::with_capacity(count * 2);
            for chunk in src.chunks_exact(4) {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bf16 = f32_to_bf16_bits(f);
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!(
            "Unsupported checkpoint tensor dtype {:?} (expected BF16, F16 or F32)",
            other
        ),
    }
}

fn expect_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        bail!("Shape mismatch for tensor {name}: expected {expected:?}, got {got:?}");
    }
    Ok(())
}

fn slice_rows_bf16(data: &[u8], cols: usize, row_start: usize, row_count: usize) -> &[u8] {
    let row_bytes = cols * BF16_BYTES;
    let start = row_start * row_bytes;
    let end = start + row_count * row_bytes;
    &data[start..end]
}

fn slice_cols_bf16(
    data: &[u8],
    rows: usize,
    total_cols: usize,
    col_start: usize,
    col_count: usize,
) -> Vec<u8> {
    let src_row_bytes = total_cols * BF16_BYTES;
    let dst_row_bytes = col_count * BF16_BYTES;
    let col_off = col_start * BF16_BYTES;
    let mut out = Vec::with_capacity(rows * dst_row_bytes);
    for r in 0..rows {
        let base = r * src_row_bytes + col_off;
        out.extend_from_slice(&data[base..base + dst_row_bytes]);
    }
    out
}

impl QwenModel {
    pub fn load(
        model_dir: &Path,
        hf: HfConfig,
        tp_rank: usize,
        tp_size: usize,
        max_tokens: usize,
        max_seqs: usize,
        stream: &CudaStream,
    ) -> Result<(Self, WeightLoadReport)> {
        if tp_size == 0 || tp_rank >= tp_size {
            bail!("Invalid TP configuration: tp_rank={tp_rank}, tp_size={tp_size}");
        }
        if hf.num_hidden_layers == 0
            || hf.hidden_size == 0
            || hf.vocab_size == 0
            || hf.intermediate_size == 0
            || hf.num_attention_heads == 0
            || hf.num_key_value_heads == 0
        {
            bail!("Model config dimensions (layers, hidden, vocab, intermediate, heads) must be positive");
        }
        if hf.num_attention_heads % tp_size != 0
            || hf.num_key_value_heads % tp_size != 0
            || hf.vocab_size % tp_size != 0
            || hf.intermediate_size % tp_size != 0
        {
            bail!("Model dimensions must be divisible by tp_size={tp_size}");
        }
        let head_dim = hf.resolved_head_dim();
        if head_dim == 0 || head_dim % 32 != 0 || head_dim > 256 {
            bail!("Unsupported head_dim={head_dim} (must be positive multiple of 32 and <= 256)");
        }
        let num_heads = hf.num_attention_heads / tp_size;
        let num_kv_heads = hf.num_key_value_heads / tp_size;
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            bail!("Invalid per-rank heads: num_heads={num_heads}, num_kv_heads={num_kv_heads}");
        }
        let total_q_dim = hf.num_attention_heads * head_dim;
        let total_kv_dim = hf.num_key_value_heads * head_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter_per_rank = hf.intermediate_size / tp_size;
        let vocab_per_rank = hf.vocab_size / tp_size;
        let vocab_start = tp_rank * vocab_per_rank;
        let vocab_end = vocab_start + vocab_per_rank;
        let hidden = hf.hidden_size;

        let mut param_bytes = 0usize;
        let mut alloc_param = |bytes: usize| -> Result<DeviceBuf> {
            param_bytes += bytes;
            DeviceBuf::alloc(bytes)
        };

        let embed_tokens = alloc_param(vocab_per_rank * hidden * BF16_BYTES)?;
        let final_norm = alloc_param(hidden * BF16_BYTES)?;
        let lm_head = if hf.tie_word_embeddings {
            None
        } else {
            Some(alloc_param(vocab_per_rank * hidden * BF16_BYTES)?)
        };

        let mut layers = Vec::with_capacity(hf.num_hidden_layers);
        for _ in 0..hf.num_hidden_layers {
            layers.push(DecoderLayerWeights {
                input_layernorm: alloc_param(hidden * BF16_BYTES)?,
                post_attention_layernorm: alloc_param(hidden * BF16_BYTES)?,
                qkv_weight: alloc_param(qkv_dim * hidden * BF16_BYTES)?,
                qkv_bias: if hf.qkv_bias() {
                    Some(alloc_param(qkv_dim * BF16_BYTES)?)
                } else {
                    None
                },
                q_norm: if hf.qk_norm() {
                    Some(alloc_param(head_dim * BF16_BYTES)?)
                } else {
                    None
                },
                k_norm: if hf.qk_norm() {
                    Some(alloc_param(head_dim * BF16_BYTES)?)
                } else {
                    None
                },
                o_proj_weight: alloc_param(hidden * q_dim * BF16_BYTES)?,
                gate_up_weight: alloc_param(2 * inter_per_rank * hidden * BF16_BYTES)?,
                down_proj_weight: alloc_param(hidden * inter_per_rank * BF16_BYTES)?,
            });
        }

        let cos_sin_cache = DeviceBuf::alloc(hf.max_position_embeddings * head_dim * 4)?;
        check(
            unsafe {
                nv_rope_build_cache(
                    cos_sin_cache.as_mut_ptr::<f32>(),
                    hf.max_position_embeddings as i32,
                    head_dim as i32,
                    hf.resolved_rope_theta(),
                    stream.raw(),
                )
            },
            "nv_rope_build_cache",
        )?;

        let report = load_safetensors_dir(model_dir, &hf, |raw_name, target, view| {
            let shape = view.shape();
            let bf16 = convert_to_bf16_bytes(view)?;

            match target {
                PackedTarget::Direct(name) => {
                    if name == "model.embed_tokens.weight" {
                        expect_shape(raw_name, shape, &[hf.vocab_size, hidden])?;
                        let slice = slice_rows_bf16(&bf16, hidden, vocab_start, vocab_per_rank);
                        // SAFETY: synchronized immediately below before `bf16` is dropped.
                        unsafe { embed_tokens.copy_from_host_async(slice, stream)? };
                    } else if name == "model.norm.weight" {
                        expect_shape(raw_name, shape, &[hidden])?;
                        unsafe { final_norm.copy_from_host_async(&bf16, stream)? };
                    } else if name == "lm_head.weight" {
                        expect_shape(raw_name, shape, &[hf.vocab_size, hidden])?;
                        if let Some(ref buf) = lm_head {
                            let slice = slice_rows_bf16(&bf16, hidden, vocab_start, vocab_per_rank);
                            unsafe { buf.copy_from_host_async(slice, stream)? };
                        }
                    } else if let Some(rest) = name.strip_prefix("model.layers.") {
                        let dot = rest
                            .find('.')
                            .ok_or_else(|| anyhow::anyhow!("Malformed layer tensor {raw_name}"))?;
                        let layer_idx: usize = rest[..dot].parse()?;
                        let layer = layers.get(layer_idx).ok_or_else(|| {
                            anyhow::anyhow!("Layer index {layer_idx} out of range for {raw_name}")
                        })?;
                        let suffix = &rest[dot + 1..];
                        match suffix {
                            "input_layernorm.weight" => {
                                expect_shape(raw_name, shape, &[hidden])?;
                                unsafe { layer.input_layernorm.copy_from_host_async(&bf16, stream)? };
                            }
                            "post_attention_layernorm.weight" => {
                                expect_shape(raw_name, shape, &[hidden])?;
                                unsafe {
                                    layer
                                        .post_attention_layernorm
                                        .copy_from_host_async(&bf16, stream)?;
                                }
                            }
                            "self_attn.q_norm.weight" => {
                                expect_shape(raw_name, shape, &[head_dim])?;
                                let buf = layer.q_norm.as_ref().ok_or_else(|| {
                                    anyhow::anyhow!("Unexpected q_norm tensor {raw_name}")
                                })?;
                                unsafe { buf.copy_from_host_async(&bf16, stream)? };
                            }
                            "self_attn.k_norm.weight" => {
                                expect_shape(raw_name, shape, &[head_dim])?;
                                let buf = layer.k_norm.as_ref().ok_or_else(|| {
                                    anyhow::anyhow!("Unexpected k_norm tensor {raw_name}")
                                })?;
                                unsafe { buf.copy_from_host_async(&bf16, stream)? };
                            }
                            "self_attn.o_proj.weight" => {
                                expect_shape(raw_name, shape, &[hidden, total_q_dim])?;
                                // RowParallelLinear: shard along dim 1 (columns)
                                if tp_size == 1 {
                                    unsafe {
                                        layer.o_proj_weight.copy_from_host_async(&bf16, stream)?;
                                    }
                                } else {
                                    let shard = slice_cols_bf16(
                                        &bf16,
                                        hidden,
                                        total_q_dim,
                                        tp_rank * q_dim,
                                        q_dim,
                                    );
                                    unsafe {
                                        layer.o_proj_weight.copy_from_host_async(&shard, stream)?;
                                    }
                                }
                            }
                            "mlp.down_proj.weight" => {
                                expect_shape(raw_name, shape, &[hidden, hf.intermediate_size])?;
                                if tp_size == 1 {
                                    unsafe {
                                        layer
                                            .down_proj_weight
                                            .copy_from_host_async(&bf16, stream)?;
                                    }
                                } else {
                                    let shard = slice_cols_bf16(
                                        &bf16,
                                        hidden,
                                        hf.intermediate_size,
                                        tp_rank * inter_per_rank,
                                        inter_per_rank,
                                    );
                                    unsafe {
                                        layer
                                            .down_proj_weight
                                            .copy_from_host_async(&shard, stream)?;
                                    }
                                }
                            }
                            other => bail!("Unhandled layer tensor {raw_name} ({other})"),
                        }
                    } else {
                        bail!("Unhandled tensor {raw_name}");
                    }
                }
                PackedTarget::Qkv { target_name, shard } => {
                    let rest = target_name
                        .strip_prefix("model.layers.")
                        .ok_or_else(|| anyhow::anyhow!("Malformed QKV tensor {raw_name}"))?;
                    let dot = rest
                        .find('.')
                        .ok_or_else(|| anyhow::anyhow!("Malformed QKV tensor {raw_name}"))?;
                    let layer_idx: usize = rest[..dot].parse()?;
                    let layer = layers.get(layer_idx).ok_or_else(|| {
                        anyhow::anyhow!("Layer index {layer_idx} out of range for {raw_name}")
                    })?;
                    let is_bias = target_name.ends_with(".bias");
                    let (row_off, row_cnt, total_rows) = match shard {
                        'q' => (0, q_dim, total_q_dim),
                        'k' => (q_dim, kv_dim, total_kv_dim),
                        'v' => (q_dim + kv_dim, kv_dim, total_kv_dim),
                        _ => unreachable!(),
                    };
                    if is_bias {
                        expect_shape(raw_name, shape, &[total_rows])?;
                        let bias_buf = layer.qkv_bias.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("Unexpected QKV bias tensor {raw_name}")
                        })?;
                        let slice = slice_rows_bf16(&bf16, 1, tp_rank * row_cnt, row_cnt);
                        unsafe {
                            bias_buf.copy_from_host_offset_async(
                                row_off * BF16_BYTES,
                                slice,
                                stream,
                            )?;
                        }
                    } else {
                        expect_shape(raw_name, shape, &[total_rows, hidden])?;
                        let slice = slice_rows_bf16(&bf16, hidden, tp_rank * row_cnt, row_cnt);
                        unsafe {
                            layer.qkv_weight.copy_from_host_offset_async(
                                row_off * hidden * BF16_BYTES,
                                slice,
                                stream,
                            )?;
                        }
                    }
                }
                PackedTarget::GateUp { target_name, shard } => {
                    let rest = target_name
                        .strip_prefix("model.layers.")
                        .ok_or_else(|| anyhow::anyhow!("Malformed GateUp tensor {raw_name}"))?;
                    let dot = rest
                        .find('.')
                        .ok_or_else(|| anyhow::anyhow!("Malformed GateUp tensor {raw_name}"))?;
                    let layer_idx: usize = rest[..dot].parse()?;
                    let layer = layers.get(layer_idx).ok_or_else(|| {
                        anyhow::anyhow!("Layer index {layer_idx} out of range for {raw_name}")
                    })?;
                    expect_shape(raw_name, shape, &[hf.intermediate_size, hidden])?;
                    let slice =
                        slice_rows_bf16(&bf16, hidden, tp_rank * inter_per_rank, inter_per_rank);
                    let row_off = shard * inter_per_rank;
                    unsafe {
                        layer.gate_up_weight.copy_from_host_offset_async(
                            row_off * hidden * BF16_BYTES,
                            slice,
                            stream,
                        )?;
                    }
                }
            }
            stream.synchronize()?;
            Ok(())
        })?;

        let scratch = ActivationScratch {
            max_tokens,
            max_seqs,
            hidden: DeviceBuf::alloc(max_tokens * hidden * BF16_BYTES)?,
            residual: DeviceBuf::alloc(max_tokens * hidden * BF16_BYTES)?,
            normed: DeviceBuf::alloc(max_tokens * hidden * BF16_BYTES)?,
            qkv: DeviceBuf::alloc(max_tokens * qkv_dim * BF16_BYTES)?,
            q: DeviceBuf::alloc(max_tokens * q_dim * BF16_BYTES)?,
            k: DeviceBuf::alloc(max_tokens * kv_dim * BF16_BYTES)?,
            v: DeviceBuf::alloc(max_tokens * kv_dim * BF16_BYTES)?,
            attn_out: DeviceBuf::alloc(max_tokens * q_dim * BF16_BYTES)?,
            gate_up: DeviceBuf::alloc(max_tokens * 2 * inter_per_rank * BF16_BYTES)?,
            mlp_mid: DeviceBuf::alloc(max_tokens * inter_per_rank * BF16_BYTES)?,
            last_hidden: DeviceBuf::alloc(max_seqs * hidden * BF16_BYTES)?,
            local_logits: DeviceBuf::alloc(max_seqs * vocab_per_rank * BF16_BYTES)?,
            gathered_logits: if tp_size > 1 {
                Some(DeviceBuf::alloc(tp_size * max_seqs * vocab_per_rank * BF16_BYTES)?)
            } else {
                None
            },
            full_logits: if tp_size > 1 {
                Some(DeviceBuf::alloc(max_seqs * hf.vocab_size * BF16_BYTES)?)
            } else {
                None
            },
        };

        let model = Self {
            softmax_scale: (head_dim as f32).powf(-0.5),
            hf,
            tp_rank,
            tp_size,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            inter_per_rank,
            vocab_per_rank,
            vocab_start,
            vocab_end,
            weights: QwenModelWeights {
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                cos_sin_cache,
                parameter_bytes: param_bytes,
            },
            scratch,
        };
        Ok((model, report))
    }

    /// Run transformer backbone (`embed_tokens -> N * DecoderLayer -> final_norm`).
    /// Writes final hidden states into `out_hidden_ptr` (`[num_tokens, hidden_size]` BF16).
    /// 100% CUDA-Graph-capture safe.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backbone(
        &self,
        input_ids: *const i64,
        positions: *const i64,
        ctx: &AttentionContext<'_>,
        out_hidden: *mut c_void,
        cublas: &CublasLt,
        nccl: Option<&NcclComm>,
        stream: &CudaStream,
    ) -> Result<()> {
        let n = ctx.num_tokens;
        let h = self.hf.hidden_size;
        let qkv_dim = self.q_dim + 2 * self.kv_dim;

        // 1. VocabParallelEmbedding
        check(
            unsafe {
                nv_embedding_bf16(
                    self.scratch.hidden.ptr(),
                    input_ids,
                    self.weights.embed_tokens.ptr(),
                    n as i32,
                    h as i32,
                    self.vocab_start as i64,
                    self.vocab_end as i64,
                    stream.raw(),
                )
            },
            "nv_embedding_bf16",
        )?;
        if self.tp_size > 1 {
            let comm = nccl.ok_or_else(|| {
                anyhow::anyhow!("tp_size={} requires an active NcclComm", self.tp_size)
            })?;
            unsafe { comm.all_reduce_bf16(self.scratch.hidden.ptr(), n * h, stream)? };
        }

        // 2. Decoder layers
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            if layer_idx == 0 {
                // First layer: residual = hidden, normed = rms_norm(hidden)
                check(
                    unsafe {
                        crate::ffi::nv_memcpy_d2d_async(
                            self.scratch.residual.ptr(),
                            self.scratch.hidden.ptr(),
                            n * h * BF16_BYTES,
                            stream.raw(),
                        )
                    },
                    "copy initial residual",
                )?;
                check(
                    unsafe {
                        nv_rms_norm_bf16(
                            self.scratch.normed.ptr(),
                            self.scratch.hidden.ptr(),
                            layer.input_layernorm.ptr(),
                            n as i32,
                            h as i32,
                            self.hf.rms_norm_eps,
                            stream.raw(),
                        )
                    },
                    "input_layernorm(0)",
                )?;
            } else {
                check(
                    unsafe {
                        nv_add_rms_norm_bf16(
                            self.scratch.normed.ptr(),
                            self.scratch.residual.ptr(),
                            self.scratch.hidden.ptr(),
                            layer.input_layernorm.ptr(),
                            n as i32,
                            h as i32,
                            self.hf.rms_norm_eps,
                            stream.raw(),
                        )
                    },
                    "input_layernorm",
                )?;
            }

            // QKV projection (ColumnParallel)
            let bias_ptr = layer
                .qkv_bias
                .as_ref()
                .map_or(ptr::null(), |b| b.ptr() as *const c_void);
            unsafe {
                cublas.gemm_bf16(
                    self.scratch.normed.ptr(),
                    layer.qkv_weight.ptr(),
                    bias_ptr,
                    self.scratch.qkv.ptr(),
                    n,
                    qkv_dim,
                    h,
                    stream,
                )?;
            }

            check(
                unsafe {
                    nv_split_qkv_bf16(
                        self.scratch.qkv.ptr(),
                        self.scratch.q.ptr(),
                        self.scratch.k.ptr(),
                        self.scratch.v.ptr(),
                        n as i32,
                        self.q_dim as i32,
                        self.kv_dim as i32,
                        stream.raw(),
                    )
                },
                "nv_split_qkv_bf16",
            )?;

            // Optional QK-Norm (Qwen3)
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                check(
                    unsafe {
                        nv_rms_norm_bf16(
                            self.scratch.q.ptr(),
                            self.scratch.q.ptr(),
                            qn.ptr(),
                            (n * self.num_heads) as i32,
                            self.head_dim as i32,
                            self.hf.rms_norm_eps,
                            stream.raw(),
                        )
                    },
                    "q_norm",
                )?;
                check(
                    unsafe {
                        nv_rms_norm_bf16(
                            self.scratch.k.ptr(),
                            self.scratch.k.ptr(),
                            kn.ptr(),
                            (n * self.num_kv_heads) as i32,
                            self.head_dim as i32,
                            self.hf.rms_norm_eps,
                            stream.raw(),
                        )
                    },
                    "k_norm",
                )?;
            }

            // Rotary Embedding
            check(
                unsafe {
                    nv_apply_rope_bf16(
                        positions,
                        self.scratch.q.ptr(),
                        self.scratch.k.ptr(),
                        self.weights.cos_sin_cache.as_ptr::<f32>(),
                        n as i32,
                        self.num_heads as i32,
                        self.num_kv_heads as i32,
                        self.head_dim as i32,
                        stream.raw(),
                    )
                },
                "nv_apply_rope_bf16",
            )?;

            // Store KV Cache + Paged Attention
            let (k_cache_ptr, v_cache_ptr) = match ctx.kv_cache {
                Some(kv) => {
                    let kc = kv.k_layer_ptr(layer_idx);
                    let vc = kv.v_layer_ptr(layer_idx);
                    check(
                        unsafe {
                            nv_store_kvcache_bf16(
                                self.scratch.k.ptr(),
                                self.scratch.v.ptr(),
                                kc,
                                vc,
                                ctx.slot_mapping,
                                n as i32,
                                self.kv_dim as i32,
                                stream.raw(),
                            )
                        },
                        "nv_store_kvcache_bf16",
                    )?;
                    (kc as *const c_void, vc as *const c_void)
                }
                None => (ptr::null(), ptr::null()),
            };

            if ctx.is_prefill {
                check(
                    unsafe {
                        nv_paged_prefill_attention_bf16(
                            self.scratch.q.ptr(),
                            self.scratch.k.ptr(),
                            self.scratch.v.ptr(),
                            k_cache_ptr,
                            v_cache_ptr,
                            self.scratch.attn_out.ptr(),
                            ctx.cu_seqlens_q,
                            ctx.cu_seqlens_k,
                            ctx.block_tables,
                            ctx.num_seqs as i32,
                            n as i32,
                            self.num_heads as i32,
                            self.num_kv_heads as i32,
                            self.head_dim as i32,
                            ctx.block_size as i32,
                            ctx.max_blocks_per_seq as i32,
                            self.softmax_scale,
                            stream.raw(),
                        )
                    },
                    "nv_paged_prefill_attention_bf16",
                )?;
            } else {
                check(
                    unsafe {
                        nv_paged_decode_attention_bf16(
                            self.scratch.q.ptr(),
                            k_cache_ptr,
                            v_cache_ptr,
                            self.scratch.attn_out.ptr(),
                            ctx.context_lens,
                            ctx.block_tables,
                            n as i32,
                            self.num_heads as i32,
                            self.num_kv_heads as i32,
                            self.head_dim as i32,
                            ctx.block_size as i32,
                            ctx.max_blocks_per_seq as i32,
                            self.softmax_scale,
                            stream.raw(),
                        )
                    },
                    "nv_paged_decode_attention_bf16",
                )?;
            }

            // O projection (RowParallel + AllReduce)
            unsafe {
                cublas.gemm_bf16(
                    self.scratch.attn_out.ptr(),
                    layer.o_proj_weight.ptr(),
                    ptr::null(),
                    self.scratch.hidden.ptr(),
                    n,
                    h,
                    self.q_dim,
                    stream,
                )?;
            }
            if self.tp_size > 1 {
                let comm = nccl.ok_or_else(|| {
                    anyhow::anyhow!("tp_size={} requires an active NcclComm", self.tp_size)
                })?;
                unsafe { comm.all_reduce_bf16(self.scratch.hidden.ptr(), n * h, stream)? };
            }

            // Post-attention RMSNorm + residual add
            check(
                unsafe {
                    nv_add_rms_norm_bf16(
                        self.scratch.normed.ptr(),
                        self.scratch.residual.ptr(),
                        self.scratch.hidden.ptr(),
                        layer.post_attention_layernorm.ptr(),
                        n as i32,
                        h as i32,
                        self.hf.rms_norm_eps,
                        stream.raw(),
                    )
                },
                "post_attention_layernorm",
            )?;

            // MLP: gate_up_proj -> SiLU * mul -> down_proj (+ AllReduce)
            unsafe {
                cublas.gemm_bf16(
                    self.scratch.normed.ptr(),
                    layer.gate_up_weight.ptr(),
                    ptr::null(),
                    self.scratch.gate_up.ptr(),
                    n,
                    2 * self.inter_per_rank,
                    h,
                    stream,
                )?;
            }
            check(
                unsafe {
                    nv_silu_and_mul_bf16(
                        self.scratch.mlp_mid.ptr(),
                        self.scratch.gate_up.ptr(),
                        n as i32,
                        self.inter_per_rank as i32,
                        stream.raw(),
                    )
                },
                "nv_silu_and_mul_bf16",
            )?;
            unsafe {
                cublas.gemm_bf16(
                    self.scratch.mlp_mid.ptr(),
                    layer.down_proj_weight.ptr(),
                    ptr::null(),
                    self.scratch.hidden.ptr(),
                    n,
                    h,
                    self.inter_per_rank,
                    stream,
                )?;
            }
            if self.tp_size > 1 {
                let comm = nccl.ok_or_else(|| {
                    anyhow::anyhow!("tp_size={} requires an active NcclComm", self.tp_size)
                })?;
                unsafe { comm.all_reduce_bf16(self.scratch.hidden.ptr(), n * h, stream)? };
            }
        }

        // 3. Final RMSNorm -> out_hidden
        check(
            unsafe {
                nv_add_rms_norm_bf16(
                    out_hidden,
                    self.scratch.residual.ptr(),
                    self.scratch.hidden.ptr(),
                    self.weights.final_norm.ptr(),
                    n as i32,
                    h as i32,
                    self.hf.rms_norm_eps,
                    stream.raw(),
                )
            },
            "final_norm",
        )?;

        Ok(())
    }

    /// Compute logits (`[num_seqs, vocab_size]` on rank 0) from backbone output `hidden_ptr`.
    pub fn compute_logits(
        &self,
        hidden_ptr: *const c_void,
        is_prefill: bool,
        num_seqs: usize,
        cu_seqlens_q: *const i32,
        cublas: &CublasLt,
        nccl: Option<&NcclComm>,
        stream: &CudaStream,
    ) -> Result<*const c_void> {
        let h = self.hf.hidden_size;
        let lm_input = if is_prefill {
            check(
                unsafe {
                    nv_gather_last_tokens_bf16(
                        self.scratch.last_hidden.ptr(),
                        hidden_ptr,
                        cu_seqlens_q,
                        num_seqs as i32,
                        h as i32,
                        stream.raw(),
                    )
                },
                "nv_gather_last_tokens_bf16",
            )?;
            self.scratch.last_hidden.ptr() as *const c_void
        } else {
            hidden_ptr
        };

        let lm_weight = self
            .weights
            .lm_head
            .as_ref()
            .unwrap_or(&self.weights.embed_tokens);

        unsafe {
            cublas.gemm_bf16(
                lm_input,
                lm_weight.ptr(),
                ptr::null(),
                self.scratch.local_logits.ptr(),
                num_seqs,
                self.vocab_per_rank,
                h,
                stream,
            )?;
        }

        if self.tp_size == 1 {
            return Ok(self.scratch.local_logits.ptr() as *const c_void);
        }

        let gathered = self.scratch.gathered_logits.as_ref().unwrap();
        let full = self.scratch.full_logits.as_ref().unwrap();
        let comm = nccl.ok_or_else(|| {
            anyhow::anyhow!("tp_size={} requires an active NcclComm", self.tp_size)
        })?;
        unsafe {
            comm.all_gather_bf16(
                self.scratch.local_logits.ptr(),
                gathered.ptr(),
                num_seqs * self.vocab_per_rank,
                stream,
            )?;
        }
        check(
            unsafe {
                nv_transpose_gathered_logits_bf16(
                    gathered.ptr(),
                    full.ptr(),
                    self.tp_size as i32,
                    num_seqs as i32,
                    self.vocab_per_rank as i32,
                    stream.raw(),
                )
            },
            "nv_transpose_gathered_logits_bf16",
        )?;
        Ok(full.ptr() as *const c_void)
    }
}
