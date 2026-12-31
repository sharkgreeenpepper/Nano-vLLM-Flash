use std::path::Path;
use std::ptr;

use nanovllm_core::{Config, PromptInput, SamplingParams, SchedulerPolicy};
use nanovllm_cuda::ffi::{
    check, nv_add_rms_norm_bf16, nv_rms_norm_bf16, nv_set_device, nv_silu_and_mul_bf16, CublasLt,
    CudaStream, DeviceBuf, NcclComm, PinnedBuf,
};
use nanovllm_cuda::create_cuda_engine;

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

    d_a.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(a_bf16.as_ptr() as *const u8, a_bf16.len() * 2) },
        &stream,
    )
    .unwrap();
    d_b.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(b_bf16.as_ptr() as *const u8, b_bf16.len() * 2) },
        &stream,
    )
    .unwrap();
    d_bias
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(bias_bf16.as_ptr() as *const u8, bias_bf16.len() * 2)
            },
            &stream,
        )
        .unwrap();

    // Without bias
    cublas
        .gemm_bf16(d_a.ptr(), d_b.ptr(), ptr::null(), d_out.ptr(), m, n, k, &stream)
        .unwrap();
    h_out.copy_from_device_async(m * n, &d_out, &stream).unwrap();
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
    cublas
        .gemm_bf16(d_a.ptr(), d_b.ptr(), d_bias.ptr(), d_out.ptr(), m, n, k, &stream)
        .unwrap();
    h_out.copy_from_device_async(m * n, &d_out, &stream).unwrap();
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
fn test_rms_norm_and_silu_mul_kernels() {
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
    let d_res = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let d_w = DeviceBuf::alloc(dim * 2).unwrap();
    let d_out = DeviceBuf::alloc(rows * dim * 2).unwrap();
    let mut h_out = PinnedBuf::<u16>::alloc(rows * dim).unwrap();

    d_x.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, rows * dim * 2) },
        &stream,
    )
    .unwrap();
    d_res
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(res_bf16.as_ptr() as *const u8, rows * dim * 2) },
            &stream,
        )
        .unwrap();
    d_w.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, dim * 2) },
        &stream,
    )
    .unwrap();

    let eps = 1e-6f32;
    check(
        unsafe { nv_rms_norm_bf16(d_out.ptr(), d_x.ptr(), d_w.ptr(), rows as i32, dim as i32, eps, stream.raw()) },
        "nv_rms_norm_bf16",
    )
    .unwrap();
    h_out.copy_from_device_async(rows * dim, &d_out, &stream).unwrap();
    stream.synchronize().unwrap();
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
    h_out.copy_from_device_async(rows * dim, &d_out, &stream).unwrap();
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
    h_mlp.copy_from_device_async(rows * inter, &d_mlp, &stream).unwrap();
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
fn test_qwen3_prefix_cache_and_chunked_prefill_parity() {
    let model_path = Path::new("/home/holly/huggingface/Qwen3-0.6B");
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
    let p2 = format!("{shared_prefix}Question: 17 + 25 =");
    let sp = SamplingParams::new(0.0, 16, false).unwrap();

    // First run populates prefix cache across >1 KV blocks
    let out1 = engine
        .generate(vec![PromptInput::Text(p1)], vec![sp])
        .unwrap();
    // Second run hits prefix cache on the shared blocks
    let out2 = engine
        .generate(vec![PromptInput::Text(p2)], vec![sp])
        .unwrap();

    assert_eq!(out1[0].token_ids, out2[0].token_ids);
    assert!(
        engine.scheduler.stats.prefix_cached_tokens >= 256,
        "Expected prefix cache hit >= 256 tokens, got {}",
        engine.scheduler.stats.prefix_cached_tokens
    );
    assert!(engine.scheduler.block_manager.used_block_ids.is_empty());
    engine.exit().unwrap();
}
