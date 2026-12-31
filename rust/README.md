# Nano-vLLM-Flash (Rust + CUDA/cuBLASLt/NCCL — Route B Rewrite)

Native Rust control plane + C++/CUDA FFI backend for **Nano-vLLM-Flash**, preserving full parity with the Python reference implementation while eliminating the GIL, `pickle` TP IPC, per-step pinned-tensor allocations, and Python serving overhead.

## Workspace Layout

```
rust/
├── csrc/
│   ├── nanovllm_cuda.h        # Pure C ABI header for Rust FFI
│   └── nanovllm_cuda.cu       # cuBLASLt BF16 GEMM, CUDA Graph, Paged FlashAttention,
│                              # RMSNorm/AddRMSNorm, RoPE, SiLU+Mul, Sampler, NCCL collectives
└── crates/
    ├── nanovllm-core/         # Config, Sequence, BlockManager (xxHash64 prefix cache),
    │                          # Scheduler (prefill_first / decode_aware / adaptive / adaptive_v2),
    │                          # mmap safetensors loader, streaming tokenizer, LLMEngine, POSIX SHM IPC
    ├── nanovllm-cuda/         # build.rs (nvcc / clang++ auto-detect), RAII FFI wrappers,
    │                          # Qwen2/Qwen3 BF16 GPU model, CudaModelRunner, DistributedCudaRunner (TP)
    └── nanovllm-server/       # Axum HTTP/SSE server + `nanovllm-rs` CLI (`generate`, `serve`, `tp-worker`)
```

## Build & Test

```bash
source "$HOME/.cargo/env"
cd rust

# Build release binary (auto-detects CUDA in $CUDA_HOME, ~/.local/cuda, or /usr/local/cuda)
cargo build --release --workspace

# Run all unit, HTTP/SSE serving, CUDA kernel, and Qwen3 prefix-cache tests
cargo test --release --workspace
```

Environment overrides for `build.rs`:
- `CUDA_HOME` / `CUDA_PATH`: path to CUDA toolkit (defaults to `~/.local/cuda` then `/usr/local/cuda`)
- `NANOVLLM_CUDA_ARCH`: comma-separated SM list (default `80,89,90` covering A100, RTX 4060, and H20/H100)
- `NANOVLLM_CUDA_COMPILER`: `nvcc` or `clang++` (auto-detects `nvcc`, falls back to `clang++ -x cuda`)

## Usage

### Offline Batched Generation

```bash
./target/release/nanovllm-rs generate \
  --model /path/to/Qwen3-0.6B \
  --policy adaptive_v2 \
  --max-seqs 16 --max-model-len 4096 --budget 2048 \
  --temperature 0 --max-tokens 64 \
  --prompt "The capital of France is" \
  --prompt "17 + 25 ="
```

### Online HTTP / SSE Server

```bash
./target/release/nanovllm-rs serve \
  --model /path/to/Qwen3-0.6B \
  --policy decode_aware --tp 1 \
  --host 127.0.0.1 --port 8000
```

Endpoints (compatible with `nanovllm/serving.py`):
- `GET /health`
- `POST /generate` (`stream: true` for SSE `event: token` / `event: done`, or `false` for JSON)
- `DELETE /requests/{request_id}`
