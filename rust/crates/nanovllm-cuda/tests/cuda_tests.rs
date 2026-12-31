use std::path::Path;
use std::ptr;

use nanovllm_core::{Config, PromptInput, SamplingParams, SchedulerPolicy};
use nanovllm_cuda::create_cuda_engine;
use nanovllm_cuda::ffi::{
    check, nv_add_rms_norm_bf16, nv_apply_rope_bf16, nv_paged_decode_attention_bf16,
    nv_paged_prefill_attention_bf16, nv_rms_norm_bf16, nv_rope_build_cache, nv_sample_bf16,
    nv_set_device, nv_silu_and_mul_bf16, nv_store_kvcache_bf16, CublasLt, CudaGraph, CudaStream,
    DeviceBuf, NcclComm, PinnedBuf,
};

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn test_nccl_compiled_and_unique_id() {
    assert!(
        NcclComm::available(),
        "Expected NCCL support to be compiled into nanovllm-cuda"
    );
    let uid = NcclComm::unique_id().expect("ncclGetUniqueId failed");
    assert!(uid.iter().any(|&b| b != 0));
}

#[test]
fn test_cublaslt_gemm_bf16_with_and_without_bias() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasLt::new(4 * 1024 * 1024).unwrap();

    let (m, n, k) = (4usize, 8usize, 16usize);
    let a_f32: Vec<f32> = (0..m * k).map(|i| ((i as f32) - 20.0) * 0.05).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) - 30.0) * 0.03).collect();
    let bias_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 0.3).collect();

    let a_bf16: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let b_bf16: Vec<u16> = b_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let bias_bf16: Vec<u16> = bias_f32.iter().map(|&v| f32_to_bf16(v)).collect();

    let d_a = DeviceBuf::alloc(a_bf16.len() * 2).unwrap();
    let d_b = DeviceBuf::alloc(b_bf16.len() * 2).unwrap();
    let d_bias = DeviceBuf::alloc(bias_bf16.len() * 2).unwrap();
    let d_out = DeviceBuf::alloc(m * n * 2).unwrap();
    let mut h_out = PinnedBuf::<u16>::alloc(m * n).unwrap();

    unsafe {
        d_a.copy_from_host_async(
            std::slice::from_raw_parts(a_bf16.as_ptr() as *const u8, a_bf16.len() * 2),
            &stream,
        )
        .unwrap();
        d_b.copy_from_host_async(
            std::slice::from_raw_parts(b_bf16.as_ptr() as *const u8, b_bf16.len() * 2),
            &stream,
        )
        .unwrap();
        d_bias
            .copy_from_host_async(
                std::slice::from_raw_parts(bias_bf16.as_ptr() as *const u8, bias_bf16.len() * 2),
                &stream,
            )
            .unwrap();

        // Without bias
        cublas
            .gemm_bf16(d_a.ptr(), d_b.ptr(), ptr::null(), d_out.ptr(), m, n, k, &stream)
            .unwrap();
        h_out.copy_from_device_async(m * n, &d_out, &stream).unwrap();
    }
    stream.synchronize().unwrap();
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += bf16_to_f32(a_bf16[r * k + j]) * bf16_to_f32(b_bf16[c * k + j]);
            }
            let got = bf16_to_f32(h_out.as_slice()[r * n + c]);
            let exp_bf16 = bf16_to_f32(f32_to_bf16(acc));
            assert!(
                (got - exp_bf16).abs() <= 0.01 * exp_bf16.abs().max(1.0),
                "no-bias ({r},{c}): got {got}, exp_bf16 {exp_bf16} (f32 {acc})"
            );
        }
    }

    // With bias
    unsafe {
        cublas
            .gemm_bf16(d_a.ptr(), d_b.ptr(), d_bias.ptr(), d_out.ptr(), m, n, k, &stream)
            .unwrap();
        h_out.copy_from_device_async(m * n, &d_out, &stream).unwrap();
    }
    stream.synchronize().unwrap();
    for r in 0..m {
        for c in 0..n {
            let mut acc = bf16_to_f32(bias_bf16[c]);
            for j in 0..k {
                acc += bf16_to_f32(a_bf16[r * k + j]) * bf16_to_f32(b_bf16[c * k + j]);
            }
            let got = bf16_to_f32(h_out.as_slice()[r * n + c]);
            let exp_bf16 = bf16_to_f32(f32_to_bf16(acc));
            assert!(
                (got - exp_bf16).abs() <= 0.01 * exp_bf16.abs().max(1.0),
                "with-bias ({r},{c}): got {got}, exp_bf16 {exp_bf16} (f32 {acc})"
            );
        }
    }
}

#[test]
fn test_rms_norm_inplace_and_silu_mul_kernels() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();

    let (rows, dim) = (3usize, 64usize);
    let x_bf16: Vec<u16> = (0..rows * dim)
        .map(|i| f32_to_bf16(((i % 17) as f32 - 8.0) * 0.25))
        .collect();
    let res_bf16: Vec<u16> = (0..rows * dim)
        .map(|i| f32_to_bf16(((i % 11) as f32 - 5.0) * 0.1))
        .collect();
    let w_bf16: Vec<u16> = (0..dim).map(|i| f32_to_bf16(0.5 + (i as f32) * 0.01)).collect();

    let d_x = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let d_x_inplace = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let d_res = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let d_w = DeviceBuf::alloc(dim * 2).unwrap();
    let d_out = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let mut h_out = PinnedBuf::<u16>::alloc(rows * dim).unwrap();
    let mut h_inplace = PinnedBuf::<u16>::alloc(rows * dim).unwrap();

    unsafe {
        let x_bytes = std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, rows * dim * 2);
        d_x.copy_from_host_async(x_bytes, &stream).unwrap();
        d_x_inplace.copy_from_host_async(x_bytes, &stream).unwrap();
        d_res
            .copy_from_host_async(
                std::slice::from_raw_parts(res_bf16.as_ptr() as *const u8, rows * dim * 2),
                &stream,
            )
            .unwrap();
        d_w.copy_from_host_async(
            std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, dim * 2),
            &stream,
        )
        .unwrap();
    }

    let eps = 1e-6f32;
    check(
        unsafe { nv_rms_norm_bf16(d_out.ptr(), d_x.ptr(), d_w.ptr(), rows as i32, dim as i32, eps, stream.raw()) },
        "nv_rms_norm_bf16",
    )
    .unwrap();
    // In-place QK-Norm call (out == x)
    check(
        unsafe {
            nv_rms_norm_bf16(
                d_x_inplace.ptr(),
                d_x_inplace.ptr(),
                d_w.ptr(),
                rows as i32,
                dim as i32,
                eps,
                stream.raw(),
            )
        },
        "nv_rms_norm_bf16(in-place)",
    )
    .unwrap();
    unsafe {
        h_out.copy_from_device_async(rows * dim, &d_out, &stream).unwrap();
        h_inplace
            .copy_from_device_async(rows * dim, &d_x_inplace, &stream)
            .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(h_out.as_slice(), h_inplace.as_slice());
    for r in 0..rows {
        let mut mean_sq = 0.0f32;
        for c in 0..dim {
            let v = bf16_to_f32(x_bf16[r * dim + c]);
            mean_sq += v * v;
        }
        let inv = (mean_sq / dim as f32 + eps).sqrt().recip();
        for c in 0..dim {
            let exp = bf16_to_f32(f32_to_bf16(bf16_to_f32(x_bf16[r * dim + c]) * inv))
                * bf16_to_f32(w_bf16[c]);
            let got = bf16_to_f32(h_out.as_slice()[r * dim + c]);
            assert!((got - exp).abs() < 0.02, "rms ({r},{c}): got {got}, exp {exp}");
        }
    }

    // AddRMSNorm
    check(
        unsafe {
            nv_add_rms_norm_bf16(
                d_out.ptr(),
                d_res.ptr(),
                d_x.ptr(),
                d_w.ptr(),
                rows as i32,
                dim as i32,
                eps,
                stream.raw(),
            )
        },
        "nv_add_rms_norm_bf16",
    )
    .unwrap();
    unsafe {
        h_out.copy_from_device_async(rows * dim, &d_out, &stream).unwrap();
    }
    stream.synchronize().unwrap();
    for r in 0..rows {
        let sum_row: Vec<f32> = (0..dim)
            .map(|c| {
                bf16_to_f32(f32_to_bf16(
                    bf16_to_f32(x_bf16[r * dim + c]) + bf16_to_f32(res_bf16[r * dim + c]),
                ))
            })
            .collect();
        let inv = (sum_row.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps)
            .sqrt()
            .recip();
        for c in 0..dim {
            let exp = bf16_to_f32(f32_to_bf16(sum_row[c] * inv)) * bf16_to_f32(w_bf16[c]);
            let got = bf16_to_f32(h_out.as_slice()[r * dim + c]);
            assert!((got - exp).abs() < 0.02, "add_rms ({r},{c}): got {got}, exp {exp}");
        }
    }

    // SiLU and Mul (dim = 2 * 32)
    let inter = dim / 2;
    let d_mlp = DeviceBuf::alloc(rows * inter * 2).unwrap();
    let mut h_mlp = PinnedBuf::<u16>::alloc(rows * inter).unwrap();
    check(
        unsafe { nv_silu_and_mul_bf16(d_mlp.ptr(), d_x.ptr(), rows as i32, inter as i32, stream.raw()) },
        "nv_silu_and_mul_bf16",
    )
    .unwrap();
    unsafe {
        h_mlp.copy_from_device_async(rows * inter, &d_mlp, &stream).unwrap();
    }
    stream.synchronize().unwrap();
    for r in 0..rows {
        for c in 0..inter {
            let g = bf16_to_f32(x_bf16[r * dim + c]);
            let u = bf16_to_f32(x_bf16[r * dim + inter + c]);
            let exp = (g / (1.0 + (-g).exp())) * u;
            let got = bf16_to_f32(h_mlp.as_slice()[r * inter + c]);
            assert!((got - exp).abs() < 0.02, "silu_mul ({r},{c}): got {got}, exp {exp}");
        }
    }
}

#[test]
fn test_gumbel_max_non_greedy_sampling_no_inf_corruption() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();

    // Large vocab (Qwen3-scale 151,936): previously FP32 rounding produced u == 1.0f -> +INF
    // at ~0.9% per draw (>99% chance of corruption over 500 draws).
    let vocab_size = 151_936usize;
    let dominant_tok = 42_123usize;
    let mut logits = vec![f32_to_bf16(-30.0); vocab_size];
    logits[dominant_tok] = f32_to_bf16(30.0);

    let d_logits = DeviceBuf::alloc(vocab_size * 2).unwrap();
    let d_temps = DeviceBuf::alloc(4).unwrap();
    let d_out = DeviceBuf::alloc(4).unwrap();
    let mut h_temps = PinnedBuf::<f32>::alloc(1).unwrap();
    h_temps.as_mut_slice()[0] = 1.0;
    let mut h_out = PinnedBuf::<i32>::alloc(1).unwrap();

    unsafe {
        d_logits
            .copy_from_host_async(
                std::slice::from_raw_parts(logits.as_ptr() as *const u8, vocab_size * 2),
                &stream,
            )
            .unwrap();
        h_temps.copy_to_device_async(1, &d_temps, &stream).unwrap();
    }
    stream.synchronize().unwrap();

    for step in 0..500u64 {
        let seed = 0x517cc1b727220a95u64 ^ step.wrapping_mul(0x9e3779b97f4a7c15);
        check(
            unsafe {
                nv_sample_bf16(
                    d_logits.ptr(),
                    d_temps.as_ptr::<f32>(),
                    d_out.as_mut_ptr::<i32>(),
                    1,
                    vocab_size as i32,
                    seed,
                    stream.raw(),
                )
            },
            "nv_sample_bf16(dominant)",
        )
        .unwrap();
        unsafe {
            h_out.copy_from_device_async(1, &d_out, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            h_out.as_slice()[0] as usize,
            dominant_tok,
            "unexpected non-dominant token at step {step}"
        );
    }

    // Categorical sampling check over 4 tokens with known softmax weights [0.7, 0.2, 0.08, 0.02]
    let probs = [0.7f32, 0.2, 0.08, 0.02];
    let cat_logits: Vec<u16> = probs.iter().map(|p| f32_to_bf16(p.ln())).collect();
    let d_cat = DeviceBuf::alloc(cat_logits.len() * 2).unwrap();
    unsafe {
        d_cat
            .copy_from_host_async(
                std::slice::from_raw_parts(cat_logits.as_ptr() as *const u8, cat_logits.len() * 2),
                &stream,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();

    let mut counts = [0usize; 4];
    let trials = 2000u64;
    for step in 0..trials {
        let seed = 0x123456789abcdef0u64 ^ step.wrapping_mul(0x9e3779b97f4a7c15);
        check(
            unsafe {
                nv_sample_bf16(
                    d_cat.ptr(),
                    d_temps.as_ptr::<f32>(),
                    d_out.as_mut_ptr::<i32>(),
                    1,
                    4,
                    seed,
                    stream.raw(),
                )
            },
            "nv_sample_bf16(categorical)",
        )
        .unwrap();
        unsafe {
            h_out.copy_from_device_async(1, &d_out, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        counts[h_out.as_slice()[0] as usize] += 1;
    }
    for (i, &p) in probs.iter().enumerate() {
        let emp = counts[i] as f32 / trials as f32;
        assert!(
            (emp - p).abs() < 0.04,
            "categorical bucket {i}: empirical {emp:.3}, expected {p:.3} (counts={counts:?})"
        );
    }
}

#[test]
fn test_rope_build_and_apply_against_cpu_ref() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();

    let max_pos = 16usize;
    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let num_tokens = 3usize;
    let rope_theta = 1_000_000.0f64;

    let d_cache = DeviceBuf::alloc(max_pos * head_dim * 4).unwrap();
    check(
        unsafe {
            nv_rope_build_cache(
                d_cache.as_mut_ptr::<f32>(),
                max_pos as i32,
                head_dim as i32,
                rope_theta,
                stream.raw(),
            )
        },
        "nv_rope_build_cache",
    )
    .unwrap();

    let positions: Vec<i64> = vec![0, 3, 11];
    let q_init: Vec<u16> = (0..num_tokens * num_heads * head_dim)
        .map(|i| f32_to_bf16(((i % 19) as f32 - 9.0) * 0.15))
        .collect();
    let k_init: Vec<u16> = (0..num_tokens * num_kv_heads * head_dim)
        .map(|i| f32_to_bf16(((i % 13) as f32 - 6.0) * 0.2))
        .collect();

    let d_pos = DeviceBuf::alloc(positions.len() * 8).unwrap();
    let d_q = DeviceBuf::alloc(q_init.len() * 2).unwrap();
    let d_k = DeviceBuf::alloc(k_init.len() * 2).unwrap();
    let mut h_q = PinnedBuf::<u16>::alloc(q_init.len()).unwrap();
    let mut h_k = PinnedBuf::<u16>::alloc(k_init.len()).unwrap();

    unsafe {
        d_pos
            .copy_from_host_async(
                std::slice::from_raw_parts(positions.as_ptr() as *const u8, positions.len() * 8),
                &stream,
            )
            .unwrap();
        d_q.copy_from_host_async(
            std::slice::from_raw_parts(q_init.as_ptr() as *const u8, q_init.len() * 2),
            &stream,
        )
        .unwrap();
        d_k.copy_from_host_async(
            std::slice::from_raw_parts(k_init.as_ptr() as *const u8, k_init.len() * 2),
            &stream,
        )
        .unwrap();
    }

    check(
        unsafe {
            nv_apply_rope_bf16(
                d_pos.as_ptr::<i64>(),
                d_q.ptr(),
                d_k.ptr(),
                d_cache.as_ptr::<f32>(),
                num_tokens as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                stream.raw(),
            )
        },
        "nv_apply_rope_bf16",
    )
    .unwrap();
    unsafe {
        h_q.copy_from_device_async(q_init.len(), &d_q, &stream).unwrap();
        h_k.copy_from_device_async(k_init.len(), &d_k, &stream).unwrap();
    }
    stream.synchronize().unwrap();

    let half = head_dim / 2;
    let check_rope = |init: &[u16], got: &[u16], heads: usize, label: &str| {
        for (t, &pos) in positions.iter().enumerate() {
            for h in 0..heads {
                let base = (t * heads + h) * head_dim;
                for d in 0..half {
                    let inv_freq = 1.0 / rope_theta.powf((2.0 * d as f64) / head_dim as f64);
                    let angle = (pos as f64 * inv_freq) as f32;
                    let c = bf16_to_f32(f32_to_bf16(angle.cos()));
                    let s = bf16_to_f32(f32_to_bf16(angle.sin()));
                    let x1 = bf16_to_f32(init[base + d]);
                    let x2 = bf16_to_f32(init[base + d + half]);
                    let exp1 = x1 * c - x2 * s;
                    let exp2 = x2 * c + x1 * s;
                    let got1 = bf16_to_f32(got[base + d]);
                    let got2 = bf16_to_f32(got[base + d + half]);
                    assert!(
                        (got1 - exp1).abs() < 0.02 && (got2 - exp2).abs() < 0.02,
                        "{label} t={t} h={h} d={d}: got ({got1},{got2}), exp ({exp1},{exp2})"
                    );
                }
            }
        }
    };
    check_rope(&q_init, h_q.as_slice(), num_heads, "Q");
    check_rope(&k_init, h_k.as_slice(), num_kv_heads, "K");
}

#[test]
fn test_paged_prefill_and_decode_attention_against_cpu_ref() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();

    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = num_kv_heads * head_dim;
    let block_size = 4usize;
    let num_blocks = 8usize;
    let scale = (head_dim as f32).powf(-0.5);

    // 6-token sequence stored across non-contiguous physical blocks [5, 2]
    let seq_len = 6usize;
    let block_table: Vec<i32> = vec![5, 2];
    let slot_mapping: Vec<i32> = (0..seq_len)
        .map(|i| block_table[i / block_size] * block_size as i32 + (i % block_size) as i32)
        .collect();

    let q_all: Vec<u16> = (0..seq_len * num_heads * head_dim)
        .map(|i| f32_to_bf16(((i * 7 % 23) as f32 - 11.0) * 0.08))
        .collect();
    let k_all: Vec<u16> = (0..seq_len * kv_dim)
        .map(|i| f32_to_bf16(((i * 5 % 19) as f32 - 9.0) * 0.08))
        .collect();
    let v_all: Vec<u16> = (0..seq_len * kv_dim)
        .map(|i| f32_to_bf16(((i * 3 % 17) as f32 - 8.0) * 0.08))
        .collect();

    let d_q = DeviceBuf::alloc(q_all.len() * 2).unwrap();
    let d_k = DeviceBuf::alloc(k_all.len() * 2).unwrap();
    let d_v = DeviceBuf::alloc(v_all.len() * 2).unwrap();
    let d_kc = DeviceBuf::zeroed(num_blocks * block_size * kv_dim * 2, &stream).unwrap();
    let d_vc = DeviceBuf::zeroed(num_blocks * block_size * kv_dim * 2, &stream).unwrap();
    let d_slots = DeviceBuf::alloc(slot_mapping.len() * 4).unwrap();
    let d_bt = DeviceBuf::alloc(block_table.len() * 4).unwrap();

    unsafe {
        d_q.copy_from_host_async(
            std::slice::from_raw_parts(q_all.as_ptr() as *const u8, q_all.len() * 2),
            &stream,
        )
        .unwrap();
        d_k.copy_from_host_async(
            std::slice::from_raw_parts(k_all.as_ptr() as *const u8, k_all.len() * 2),
            &stream,
        )
        .unwrap();
        d_v.copy_from_host_async(
            std::slice::from_raw_parts(v_all.as_ptr() as *const u8, v_all.len() * 2),
            &stream,
        )
        .unwrap();
        d_slots
            .copy_from_host_async(
                std::slice::from_raw_parts(slot_mapping.as_ptr() as *const u8, slot_mapping.len() * 4),
                &stream,
            )
            .unwrap();
        d_bt.copy_from_host_async(
            std::slice::from_raw_parts(block_table.as_ptr() as *const u8, block_table.len() * 4),
            &stream,
        )
        .unwrap();
    }

    // Store all 6 K/V tokens into paged KV cache
    check(
        unsafe {
            nv_store_kvcache_bf16(
                d_k.ptr(),
                d_v.ptr(),
                d_kc.ptr(),
                d_vc.ptr(),
                d_slots.as_ptr::<i32>(),
                seq_len as i32,
                kv_dim as i32,
                stream.raw(),
            )
        },
        "nv_store_kvcache_bf16",
    )
    .unwrap();

    // CPU reference helper for causal GQA attention at query position `q_pos` attending to `0..=q_pos`
    let cpu_attn = |q_pos: usize, head: usize| -> Vec<f32> {
        let kv_head = head / (num_heads / num_kv_heads);
        let q_base = (q_pos * num_heads + head) * head_dim;
        let mut scores = Vec::with_capacity(q_pos + 1);
        for k_pos in 0..=q_pos {
            let k_base = (k_pos * num_kv_heads + kv_head) * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += bf16_to_f32(q_all[q_base + d]) * bf16_to_f32(k_all[k_base + d]);
            }
            scores.push(dot * scale);
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; head_dim];
        for (k_pos, &e) in exps.iter().enumerate() {
            let w = e / sum_e;
            let v_base = (k_pos * num_kv_heads + kv_head) * head_dim;
            for d in 0..head_dim {
                out[d] += w * bf16_to_f32(v_all[v_base + d]);
            }
        }
        out
    };

    // 1. Paged Prefill with prefix cache: Q has only last 2 tokens (positions 4, 5), K has all 6 tokens!
    let q_suffix_tokens = 2usize;
    let cu_q: [i32; 2] = [0, q_suffix_tokens as i32];
    let cu_k: [i32; 2] = [0, seq_len as i32];
    let d_cu_q = DeviceBuf::alloc(8).unwrap();
    let d_cu_k = DeviceBuf::alloc(8).unwrap();
    let d_prefill_out = DeviceBuf::alloc(q_suffix_tokens * num_heads * head_dim * 2).unwrap();
    let mut h_prefill_out = PinnedBuf::<u16>::alloc(q_suffix_tokens * num_heads * head_dim).unwrap();
    unsafe {
        d_cu_q
            .copy_from_host_async(std::slice::from_raw_parts(cu_q.as_ptr() as *const u8, 8), &stream)
            .unwrap();
        d_cu_k
            .copy_from_host_async(std::slice::from_raw_parts(cu_k.as_ptr() as *const u8, 8), &stream)
            .unwrap();
    }
    let q_suffix_ptr = d_q.byte_offset(4 * num_heads * head_dim * 2);
    check(
        unsafe {
            nv_paged_prefill_attention_bf16(
                q_suffix_ptr,
                ptr::null(),
                ptr::null(),
                d_kc.ptr(),
                d_vc.ptr(),
                d_prefill_out.ptr(),
                d_cu_q.as_ptr::<i32>(),
                d_cu_k.as_ptr::<i32>(),
                d_bt.as_ptr::<i32>(),
                1,
                q_suffix_tokens as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                block_size as i32,
                block_table.len() as i32,
                scale,
                stream.raw(),
            )
        },
        "nv_paged_prefill_attention_bf16(paged)",
    )
    .unwrap();
    unsafe {
        h_prefill_out
            .copy_from_device_async(q_suffix_tokens * num_heads * head_dim, &d_prefill_out, &stream)
            .unwrap();
    }
    stream.synchronize().unwrap();
    for local_q in 0..q_suffix_tokens {
        let q_pos = 4 + local_q;
        for h in 0..num_heads {
            let exp = cpu_attn(q_pos, h);
            let base = (local_q * num_heads + h) * head_dim;
            for d in 0..head_dim {
                let got = bf16_to_f32(h_prefill_out.as_slice()[base + d]);
                assert!(
                    (got - exp[d]).abs() < 0.01,
                    "paged prefill q_pos={q_pos} h={h} d={d}: got {got}, exp {}",
                    exp[d]
                );
            }
        }
    }

    // 2. Paged Decode at last token (q_pos = 5, context_len = 6)
    let ctx_lens: [i32; 1] = [seq_len as i32];
    let d_ctx = DeviceBuf::alloc(4).unwrap();
    let d_dec_out = DeviceBuf::alloc(num_heads * head_dim * 2).unwrap();
    let mut h_dec_out = PinnedBuf::<u16>::alloc(num_heads * head_dim).unwrap();
    unsafe {
        d_ctx
            .copy_from_host_async(std::slice::from_raw_parts(ctx_lens.as_ptr() as *const u8, 4), &stream)
            .unwrap();
    }
    let q_last_ptr = d_q.byte_offset(5 * num_heads * head_dim * 2);
    check(
        unsafe {
            nv_paged_decode_attention_bf16(
                q_last_ptr,
                d_kc.ptr(),
                d_vc.ptr(),
                d_dec_out.ptr(),
                d_ctx.as_ptr::<i32>(),
                d_bt.as_ptr::<i32>(),
                1,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                block_size as i32,
                block_table.len() as i32,
                scale,
                stream.raw(),
            )
        },
        "nv_paged_decode_attention_bf16",
    )
    .unwrap();
    unsafe {
        h_dec_out
            .copy_from_device_async(num_heads * head_dim, &d_dec_out, &stream)
            .unwrap();
    }
    stream.synchronize().unwrap();
    for h in 0..num_heads {
        let exp = cpu_attn(5, h);
        let base = h * head_dim;
        for d in 0..head_dim {
            let got = bf16_to_f32(h_dec_out.as_slice()[base + d]);
            assert!(
                (got - exp[d]).abs() < 0.01,
                "paged decode h={h} d={d}: got {got}, exp {}",
                exp[d]
            );
        }
    }
}

#[test]
fn test_cuda_graph_capture_launch_and_error_cleanup() {
    check(unsafe { nv_set_device(0) }, "nv_set_device").unwrap();
    let stream = CudaStream::new().unwrap();

    // Closure returning Err must end capture cleanly without leaking or poisoning stream.
    let err_res = CudaGraph::capture(&stream, || anyhow::bail!("intentional capture error"));
    assert!(err_res.is_err());

    // Stream must still be usable for valid graph capture & replay.
    let (rows, dim) = (2usize, 64usize);
    let x_bf16: Vec<u16> = (0..rows * dim).map(|i| f32_to_bf16((i as f32) * 0.05)).collect();
    let w_bf16: Vec<u16> = vec![f32_to_bf16(1.0); dim];
    let d_x = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let d_w = DeviceBuf::alloc(dim * 2).unwrap();
    let d_out = DeviceBuf::zeroed(rows * dim * 2, &stream).unwrap();
    let mut h_out = PinnedBuf::<u16>::alloc(rows * dim).unwrap();
    unsafe {
        d_x.copy_from_host_async(
            std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, x_bf16.len() * 2),
            &stream,
        )
        .unwrap();
        d_w.copy_from_host_async(
            std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2),
            &stream,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();

    let graph = CudaGraph::capture(&stream, || {
        check(
            unsafe {
                nv_rms_norm_bf16(
                    d_out.ptr(),
                    d_x.ptr(),
                    d_w.ptr(),
                    rows as i32,
                    dim as i32,
                    1e-6,
                    stream.raw(),
                )
            },
            "graph rms_norm",
        )
    })
    .unwrap();
    graph.launch(&stream).unwrap();
    unsafe {
        h_out.copy_from_device_async(rows * dim, &d_out, &stream).unwrap();
    }
    stream.synchronize().unwrap();
    // Output must be non-zero finite normalized values
    assert!(h_out.as_slice().iter().any(|&b| bf16_to_f32(b).abs() > 0.1));
}

#[test]
fn test_qwen3_prefix_cache_and_chunked_prefill_parity() {
    let Some(model_dir) = std::env::var_os("NANOVLLM_TEST_MODEL") else {
        return;
    };
    let model_path = Path::new(&model_dir);
    if !model_path.exists() {
        return;
    }
    let mut cfg = Config::from_model_dir(model_path).unwrap();
    cfg.scheduler_policy = SchedulerPolicy::AdaptiveV2;
    cfg.max_num_seqs = 4;
    cfg.max_model_len = 2048;
    cfg.max_num_batched_tokens = 256;
    cfg.gpu_memory_utilization = 0.55;

    let mut engine = create_cuda_engine(cfg).unwrap();
    let shared_prefix = "The quick brown fox jumps over the lazy dog. ".repeat(32);
    let p1 = format!("{shared_prefix}Question: 17 + 25 =");
    let p2_same = format!("{shared_prefix}Question: 17 + 25 =");
    let p3_divergent = format!("{shared_prefix}Question: What is the capital of France?");
    let sp = SamplingParams::new(0.0, 16, false).unwrap();

    // First run populates prefix cache across >1 KV blocks
    let out1 = engine
        .generate(vec![PromptInput::Text(p1)], vec![sp])
        .unwrap();
    // Second run hits full prefix blocks and matches cold run identically
    let out2 = engine
        .generate(vec![PromptInput::Text(p2_same)], vec![sp])
        .unwrap();
    assert_eq!(out1[0].token_ids, out2[0].token_ids);

    // Third run shares the cached prefix blocks but diverges in the suffix (partial hit!)
    let cached_before = engine.scheduler.stats.prefix_cached_tokens;
    let out3 = engine
        .generate(vec![PromptInput::Text(p3_divergent)], vec![sp])
        .unwrap();
    assert_ne!(out3[0].token_ids, out1[0].token_ids);
    assert!(
        engine.scheduler.stats.prefix_cached_tokens > cached_before,
        "Expected partial prefix cache hit on divergent suffix"
    );
    assert!(
        cached_before >= 256,
        "Expected prefix cache hit >= 256 tokens, got {cached_before}"
    );
    assert!(engine.scheduler.block_manager.used_block_ids.is_empty());
    engine.exit().unwrap();
}
