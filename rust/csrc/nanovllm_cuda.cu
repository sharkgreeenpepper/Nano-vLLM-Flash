#include "nanovllm_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cmath>
#include <cstdio>
#include <cstring>

static thread_local char g_last_error[512] = "";

static int set_cuda_err(cudaError_t err, const char* ctx) {
    if (err == cudaSuccess) return 0;
    std::snprintf(g_last_error, sizeof(g_last_error), "%s: %s", ctx, cudaGetErrorString(err));
    return static_cast<int>(err);
}

static int set_cublas_err(cublasStatus_t st, const char* ctx) {
    if (st == CUBLAS_STATUS_SUCCESS) return 0;
    std::snprintf(g_last_error, sizeof(g_last_error), "%s: cublasStatus=%d", ctx, static_cast<int>(st));
    return static_cast<int>(st);
}

static int set_arg_err(const char* msg) {
    std::snprintf(g_last_error, sizeof(g_last_error), "Invalid argument: %s", msg);
    return static_cast<int>(cudaErrorInvalidValue);
}

const char* nv_last_error_string(void) {
    return g_last_error;
}

// ============================================================================
// Device, Memory, Stream, CUDA Graph
// ============================================================================

struct NvStreamOpaque {
    cudaStream_t stream;
};

struct NvGraphOpaque {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
};

int nv_set_device(int device) {
    return set_cuda_err(cudaSetDevice(device), "cudaSetDevice");
}

int nv_device_count(int* count) {
    return set_cuda_err(cudaGetDeviceCount(count), "cudaGetDeviceCount");
}

int nv_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    return set_cuda_err(cudaMemGetInfo(free_bytes, total_bytes), "cudaMemGetInfo");
}

int nv_device_synchronize(void) {
    return set_cuda_err(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

int nv_malloc(void** ptr, size_t bytes) {
    return set_cuda_err(cudaMalloc(ptr, bytes), "cudaMalloc");
}

int nv_free(void* ptr) {
    if (!ptr) return 0;
    return set_cuda_err(cudaFree(ptr), "cudaFree");
}

int nv_malloc_host(void** ptr, size_t bytes) {
    return set_cuda_err(cudaMallocHost(ptr, bytes), "cudaMallocHost");
}

int nv_free_host(void* ptr) {
    if (!ptr) return 0;
    return set_cuda_err(cudaFreeHost(ptr), "cudaFreeHost");
}

int nv_memset_async(void* ptr, int value, size_t bytes, NvStream s) {
    return set_cuda_err(cudaMemsetAsync(ptr, value, bytes, s ? s->stream : nullptr), "cudaMemsetAsync");
}

int nv_memcpy_h2d_async(void* dst, const void* src, size_t bytes, NvStream s) {
    return set_cuda_err(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s ? s->stream : nullptr),
        "cudaMemcpyAsync(H2D)"
    );
}

int nv_memcpy_d2h_async(void* dst, const void* src, size_t bytes, NvStream s) {
    return set_cuda_err(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s ? s->stream : nullptr),
        "cudaMemcpyAsync(D2H)"
    );
}

int nv_memcpy_d2d_async(void* dst, const void* src, size_t bytes, NvStream s) {
    return set_cuda_err(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s ? s->stream : nullptr),
        "cudaMemcpyAsync(D2D)"
    );
}

int nv_stream_create(NvStream* out) {
    auto* s = new NvStreamOpaque{};
    cudaError_t err = cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        delete s;
        return set_cuda_err(err, "cudaStreamCreateWithFlags");
    }
    *out = s;
    return 0;
}

int nv_stream_destroy(NvStream s) {
    if (!s) return 0;
    cudaError_t err = cudaStreamDestroy(s->stream);
    delete s;
    return set_cuda_err(err, "cudaStreamDestroy");
}

int nv_stream_synchronize(NvStream s) {
    return set_cuda_err(cudaStreamSynchronize(s ? s->stream : nullptr), "cudaStreamSynchronize");
}

int nv_graph_begin_capture(NvStream s) {
    if (!s) return set_arg_err("nv_graph_begin_capture: null stream");
    return set_cuda_err(
        cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeRelaxed),
        "cudaStreamBeginCapture"
    );
}

int nv_graph_end_capture(NvStream s, NvGraph* out_graph) {
    if (!s || !out_graph) return set_arg_err("nv_graph_end_capture: null stream or out_graph");
    *out_graph = nullptr;
    auto* g = new NvGraphOpaque{};
    cudaError_t err = cudaStreamEndCapture(s->stream, &g->graph);
    if (err != cudaSuccess) {
        delete g;
        return set_cuda_err(err, "cudaStreamEndCapture");
    }
    err = cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(g->graph);
        delete g;
        return set_cuda_err(err, "cudaGraphInstantiate");
    }
    *out_graph = g;
    return 0;
}

int nv_graph_launch(NvGraph g, NvStream s) {
    if (!g || !s) return set_arg_err("nv_graph_launch: null graph or stream");
    return set_cuda_err(cudaGraphLaunch(g->exec, s->stream), "cudaGraphLaunch");
}

int nv_graph_destroy(NvGraph g) {
    if (!g) return 0;
    if (g->exec) cudaGraphExecDestroy(g->exec);
    if (g->graph) cudaGraphDestroy(g->graph);
    delete g;
    return 0;
}

// ============================================================================
// cuBLASLt BF16 GEMM (with optional BF16 bias epilogue + fallback)
// ============================================================================

struct NvCublasLtOpaque {
    cublasLtHandle_t handle;
    void* workspace;
    size_t workspace_bytes;
};

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ bias,
                                     size_t total, size_t n) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        size_t col = idx % n;
        float v = __bfloat162float(out[idx]) + __bfloat162float(bias[col]);
        out[idx] = __float2bfloat16(v);
    }
}

int nv_cublaslt_create(NvCublasLt* out, size_t workspace_bytes) {
    auto* h = new NvCublasLtOpaque{};
    cublasStatus_t st = cublasLtCreate(&h->handle);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete h;
        return set_cublas_err(st, "cublasLtCreate");
    }
    h->workspace_bytes = workspace_bytes;
    h->workspace = nullptr;
    if (workspace_bytes > 0) {
        cudaError_t err = cudaMalloc(&h->workspace, workspace_bytes);
        if (err != cudaSuccess) {
            cublasLtDestroy(h->handle);
            delete h;
            return set_cuda_err(err, "cudaMalloc(cublasLt workspace)");
        }
    }
    *out = h;
    return 0;
}

int nv_cublaslt_destroy(NvCublasLt h) {
    if (!h) return 0;
    if (h->workspace) cudaFree(h->workspace);
    cublasLtDestroy(h->handle);
    delete h;
    return 0;
}

int nv_cublaslt_gemm_bf16(
    NvCublasLt h,
    const void* a_bf16,
    const void* b_bf16,
    const void* bias_bf16,
    void* d_bf16,
    int m,
    int n,
    int k,
    NvStream s
) {
    if (!h) return set_arg_err("nv_cublaslt_gemm_bf16: null cublasLt handle");
    if (m < 0 || n < 0 || k < 0) return set_arg_err("nv_cublaslt_gemm_bf16: negative dimension");
    if (m == 0 || n == 0 || k == 0) return 0;
    if (!a_bf16 || !b_bf16 || !d_bf16) {
        return set_arg_err("nv_cublaslt_gemm_bf16: null matrix pointer");
    }
    cudaStream_t stream = s ? s->stream : nullptr;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr; // Weight B[n, k] row-major == [k, n] col-major
    cublasLtMatrixLayout_t a_desc = nullptr; // Input  A[m, k] row-major == [k, m] col-major
    cublasLtMatrixLayout_t d_desc = nullptr; // Output D[m, n] row-major == [n, m] col-major
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    #define CHECK_CUBLAS(expr, ctx)                       \
        do {                                              \
            cublasStatus_t _st = (expr);                  \
            if (_st != CUBLAS_STATUS_SUCCESS) {           \
                cleanup();                                \
                return set_cublas_err(_st, (ctx));        \
            }                                             \
        } while (0)

    CHECK_CUBLAS(
        cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
        "cublasLtMatmulDescCreate"
    );

    cublasOperation_t trans_a = CUBLAS_OP_T;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    CHECK_CUBLAS(
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)),
        "MatmulDescSetAttribute(TRANSA)"
    );
    CHECK_CUBLAS(
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)),
        "MatmulDescSetAttribute(TRANSB)"
    );

    bool fused_bias = false;
    if (bias_bf16 != nullptr) {
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        cudaDataType_t bias_type = CUDA_R_16BF;
        CHECK_CUBLAS(
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
            "MatmulDescSetAttribute(EPILOGUE)"
        );
        CHECK_CUBLAS(
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16, sizeof(bias_bf16)),
            "MatmulDescSetAttribute(BIAS_POINTER)"
        );
        CHECK_CUBLAS(
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)),
            "MatmulDescSetAttribute(BIAS_DATA_TYPE)"
        );
        fused_bias = true;
    }

    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, k, n, k), "MatrixLayoutCreate(B)");
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, k, m, k), "MatrixLayoutCreate(A)");
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF, n, m, n), "MatrixLayoutCreate(D)");

    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref), "MatmulPreferenceCreate");
    CHECK_CUBLAS(
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &h->workspace_bytes, sizeof(h->workspace_bytes)
        ),
        "MatmulPreferenceSetAttribute(MAX_WORKSPACE)"
    );

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        h->handle, op_desc, b_desc, a_desc, d_desc, d_desc, pref, 1, &heur, &returned
    );

    bool need_bias_fallback = false;
    if ((st != CUBLAS_STATUS_SUCCESS || returned == 0) && fused_bias) {
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
        CHECK_CUBLAS(
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
            "MatmulDescSetAttribute(EPILOGUE_DEFAULT)"
        );
        st = cublasLtMatmulAlgoGetHeuristic(
            h->handle, op_desc, b_desc, a_desc, d_desc, d_desc, pref, 1, &heur, &returned
        );
        need_bias_fallback = true;
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    const cublasLtMatmulAlgo_t* algo_ptr = (st == CUBLAS_STATUS_SUCCESS && returned > 0) ? &heur.algo : nullptr;
    st = cublasLtMatmul(
        h->handle,
        op_desc,
        &alpha,
        b_bf16, b_desc,
        a_bf16, a_desc,
        &beta,
        d_bf16, d_desc,
        d_bf16, d_desc,
        algo_ptr,
        h->workspace,
        h->workspace_bytes,
        stream
    );

    #undef CHECK_CUBLAS
    cleanup();

    if (st != CUBLAS_STATUS_SUCCESS) {
        return set_cublas_err(st, "cublasLtMatmul");
    }

    if (need_bias_fallback && bias_bf16 != nullptr) {
        size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
        constexpr int threads = 256;
        size_t blocks_needed = (total + threads - 1) / threads;
        unsigned int blocks = blocks_needed > 65535u * 1024u
            ? 65535u * 1024u
            : static_cast<unsigned int>(blocks_needed);
        add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(d_bf16),
            static_cast<const __nv_bfloat16*>(bias_bf16),
            total,
            static_cast<size_t>(n)
        );
        return set_cuda_err(cudaGetLastError(), "add_bias_bf16_kernel");
    }
    return 0;
}

// ============================================================================
// Transformer Kernels (BF16)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__global__ void embedding_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const int64_t* __restrict__ input_ids,
    const __nv_bfloat16* __restrict__ weight,
    int hidden_size,
    int64_t vocab_start,
    int64_t vocab_end
) {
    int row = blockIdx.x;
    int64_t tok = input_ids[row];
    __nv_bfloat16* dst = out + static_cast<size_t>(row) * hidden_size;
    bool in_range = (tok >= vocab_start && tok < vocab_end);
    const __nv_bfloat16* src = in_range
        ? (weight + static_cast<size_t>(tok - vocab_start) * hidden_size)
        : nullptr;
    for (int c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        dst[c] = in_range ? src[c] : __float2bfloat16(0.0f);
    }
}

int nv_embedding_bf16(
    void* out_bf16,
    const int64_t* input_ids,
    const void* weight_bf16,
    int num_tokens,
    int hidden_size,
    int64_t vocab_start,
    int64_t vocab_end,
    NvStream s
) {
    if (num_tokens == 0) return 0;
    int threads = hidden_size < 256 ? 128 : 256;
    embedding_bf16_kernel<<<num_tokens, threads, 0, s ? s->stream : nullptr>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        input_ids,
        static_cast<const __nv_bfloat16*>(weight_bf16),
        hidden_size,
        vocab_start,
        vocab_end
    );
    return set_cuda_err(cudaGetLastError(), "embedding_bf16_kernel");
}

// Note: out and x may alias (e.g. in-place QK-Norm), so do NOT mark them __restrict__.
__global__ void rms_norm_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    float scale = inv_rms;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        // Match Transformers/Nano-vLLM precision cast order: (x_f32 * rsqrt).to(bf16) * weight_bf16
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[i]) * scale);
        out_row[i] = __hmul(normed, weight[i]);
    }
}

int nv_rms_norm_bf16(
    void* out_bf16,
    const void* x_bf16,
    const void* weight_bf16,
    int num_rows,
    int hidden_size,
    float eps,
    NvStream s
) {
    if (num_rows == 0) return 0;
    int threads = hidden_size <= 128 ? 128 : 256;
    rms_norm_bf16_kernel<<<num_rows, threads, 0, s ? s->stream : nullptr>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        hidden_size,
        eps
    );
    return set_cuda_err(cudaGetLastError(), "rms_norm_bf16_kernel");
}

__global__ void add_rms_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* res_row = residual + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        // Add in BF16 first (matching nanovllm/layers/layernorm.py)
        __nv_bfloat16 r = __hadd(x_row[i], res_row[i]);
        res_row[i] = r;
        float v = __bfloat162float(r);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    float scale = inv_rms;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(res_row[i]) * scale);
        out_row[i] = __hmul(normed, weight[i]);
    }
}

int nv_add_rms_norm_bf16(
    void* out_bf16,
    void* residual_bf16,
    const void* x_bf16,
    const void* weight_bf16,
    int num_rows,
    int hidden_size,
    float eps,
    NvStream s
) {
    if (num_rows == 0) return 0;
    int threads = hidden_size <= 128 ? 128 : 256;
    add_rms_norm_bf16_kernel<<<num_rows, threads, 0, s ? s->stream : nullptr>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<__nv_bfloat16*>(residual_bf16),
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        hidden_size,
        eps
    );
    return set_cuda_err(cudaGetLastError(), "add_rms_norm_bf16_kernel");
}

__global__ void split_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    int q_dim,
    int kv_dim
) {
    int tok = blockIdx.x;
    int qkv_dim = q_dim + 2 * kv_dim;
    const __nv_bfloat16* src = qkv + static_cast<size_t>(tok) * qkv_dim;
    __nv_bfloat16* q_dst = q + static_cast<size_t>(tok) * q_dim;
    __nv_bfloat16* k_dst = k + static_cast<size_t>(tok) * kv_dim;
    __nv_bfloat16* v_dst = v + static_cast<size_t>(tok) * kv_dim;

    for (int i = threadIdx.x; i < q_dim; i += blockDim.x) {
        q_dst[i] = src[i];
    }
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        k_dst[i] = src[q_dim + i];
        v_dst[i] = src[q_dim + kv_dim + i];
    }
}

int nv_split_qkv_bf16(
    const void* qkv_bf16,
    void* q_bf16,
    void* k_bf16,
    void* v_bf16,
    int num_tokens,
    int q_dim,
    int kv_dim,
    NvStream s
) {
    if (num_tokens == 0) return 0;
    split_qkv_bf16_kernel<<<num_tokens, 256, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        static_cast<__nv_bfloat16*>(q_bf16),
        static_cast<__nv_bfloat16*>(k_bf16),
        static_cast<__nv_bfloat16*>(v_bf16),
        q_dim,
        kv_dim
    );
    return set_cuda_err(cudaGetLastError(), "split_qkv_bf16_kernel");
}

__global__ void rope_build_cache_kernel(
    float* __restrict__ cache,
    int max_pos,
    int head_dim,
    double rope_theta
) {
    int pos = blockIdx.x;
    int half = head_dim / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double exponent = (2.0 * static_cast<double>(i)) / static_cast<double>(head_dim);
        double inv_freq = 1.0 / pow(rope_theta, exponent);
        float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
        cache[static_cast<size_t>(pos) * head_dim + i] = cosf(angle);
        cache[static_cast<size_t>(pos) * head_dim + half + i] = sinf(angle);
    }
}

int nv_rope_build_cache(
    float* cos_sin_cache,
    int max_pos,
    int head_dim,
    double rope_theta,
    NvStream s
) {
    int threads = head_dim / 2;
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;
    rope_build_cache_kernel<<<max_pos, threads, 0, s ? s->stream : nullptr>>>(
        cos_sin_cache, max_pos, head_dim, rope_theta
    );
    return set_cuda_err(cudaGetLastError(), "rope_build_cache_kernel");
}

__global__ void apply_rope_bf16_kernel(
    const int64_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_sin_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim
) {
    int tok = blockIdx.x;
    int64_t pos = positions[tok];
    int half = head_dim / 2;
    const float* cs = cos_sin_cache + static_cast<size_t>(pos) * head_dim;
    const float* cos_ptr = cs;
    const float* sin_ptr = cs + half;

    int total_q = num_heads * half;
    for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
        int h = idx / half;
        int d = idx % half;
        __nv_bfloat16* qh = q + (static_cast<size_t>(tok) * num_heads + h) * head_dim;
        __nv_bfloat16 c = __float2bfloat16(cos_ptr[d]);
        __nv_bfloat16 s = __float2bfloat16(sin_ptr[d]);
        float x1 = __bfloat162float(qh[d]);
        float x2 = __bfloat162float(qh[d + half]);
        float cf = __bfloat162float(c);
        float sf = __bfloat162float(s);
        qh[d] = __float2bfloat16(x1 * cf - x2 * sf);
        qh[d + half] = __float2bfloat16(x2 * cf + x1 * sf);
    }

    int total_k = num_kv_heads * half;
    for (int idx = threadIdx.x; idx < total_k; idx += blockDim.x) {
        int h = idx / half;
        int d = idx % half;
        __nv_bfloat16* kh = k + (static_cast<size_t>(tok) * num_kv_heads + h) * head_dim;
        __nv_bfloat16 c = __float2bfloat16(cos_ptr[d]);
        __nv_bfloat16 s = __float2bfloat16(sin_ptr[d]);
        float x1 = __bfloat162float(kh[d]);
        float x2 = __bfloat162float(kh[d + half]);
        float cf = __bfloat162float(c);
        float sf = __bfloat162float(s);
        kh[d] = __float2bfloat16(x1 * cf - x2 * sf);
        kh[d + half] = __float2bfloat16(x2 * cf + x1 * sf);
    }
}

int nv_apply_rope_bf16(
    const int64_t* positions,
    void* q_bf16,
    void* k_bf16,
    const float* cos_sin_cache,
    int num_tokens,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    NvStream s
) {
    if (num_tokens == 0) return 0;
    apply_rope_bf16_kernel<<<num_tokens, 256, 0, s ? s->stream : nullptr>>>(
        positions,
        static_cast<__nv_bfloat16*>(q_bf16),
        static_cast<__nv_bfloat16*>(k_bf16),
        cos_sin_cache,
        num_heads,
        num_kv_heads,
        head_dim
    );
    return set_cuda_err(cudaGetLastError(), "apply_rope_bf16_kernel");
}

__global__ void store_kvcache_bf16_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ slot_mapping,
    int kv_dim
) {
    int idx = blockIdx.x;
    int32_t slot = slot_mapping[idx];
    if (slot < 0) return;
    const __nv_bfloat16* k_src = k + static_cast<size_t>(idx) * kv_dim;
    const __nv_bfloat16* v_src = v + static_cast<size_t>(idx) * kv_dim;
    __nv_bfloat16* k_dst = k_cache + static_cast<size_t>(slot) * kv_dim;
    __nv_bfloat16* v_dst = v_cache + static_cast<size_t>(slot) * kv_dim;

    for (int d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        k_dst[d] = k_src[d];
        v_dst[d] = v_src[d];
    }
}

int nv_store_kvcache_bf16(
    const void* k_bf16,
    const void* v_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const int32_t* slot_mapping,
    int num_tokens,
    int kv_dim,
    NvStream s
) {
    if (num_tokens == 0) return 0;
    store_kvcache_bf16_kernel<<<num_tokens, 256, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16),
        static_cast<__nv_bfloat16*>(v_cache_bf16),
        slot_mapping,
        kv_dim
    );
    return set_cuda_err(cudaGetLastError(), "store_kvcache_bf16_kernel");
}

// ============================================================================
// Paged FlashAttention (Prefill & Decode) with Online Softmax + Multi-Warp Merge
// Supports head_dim <= 256 (Q/O per thread up to 8 floats across 32-thread warp)
// ============================================================================

template <int NUM_WARPS>
__global__ void paged_prefill_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_contig,
    const __nv_bfloat16* __restrict__ v_contig,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    const int32_t* __restrict__ block_tables,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale
) {
    int q_global = blockIdx.x;
    int head = blockIdx.y;

    // Locate which sequence owns q_global (binary search over cu_seqlens_q)
    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens_q[mid] <= q_global) lo = mid;
        else hi = mid - 1;
    }
    int seq_idx = lo;
    int q_start = cu_seqlens_q[seq_idx];
    int q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    int k_start = cu_seqlens_k[seq_idx];
    int k_len = cu_seqlens_k[seq_idx + 1] - k_start;
    int local_q = q_global - q_start;
    // Causal upper bound in K space (accounts for prefix cache offset k_len - q_len)
    int max_k = (k_len - q_len) + local_q;

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int elems = head_dim / 32; // e.g., 4 for head_dim=128

    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(q_global) * num_heads + head) * head_dim;
    float q_reg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems) {
            q_reg[e] = __bfloat162float(q_ptr[lane + e * 32]) * softmax_scale;
        } else {
            q_reg[e] = 0.0f;
        }
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* bt = block_tables ? (block_tables + static_cast<size_t>(seq_idx) * max_blocks_per_seq) : nullptr;
    size_t kv_stride_tok = static_cast<size_t>(num_kv_heads) * head_dim;
    size_t kv_head_off = static_cast<size_t>(kv_head) * head_dim;

    for (int ki = wid; ki <= max_k; ki += NUM_WARPS) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (bt != nullptr) {
            int blk_id = bt[ki / block_size];
            size_t slot = static_cast<size_t>(blk_id) * block_size + (ki % block_size);
            k_ptr = k_cache + slot * kv_stride_tok + kv_head_off;
            v_ptr = v_cache + slot * kv_stride_tok + kv_head_off;
        } else {
            size_t pos = static_cast<size_t>(k_start + ki);
            k_ptr = k_contig + pos * kv_stride_tok + kv_head_off;
            v_ptr = v_contig + pos * kv_stride_tok + kv_head_off;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                dot += q_reg[e] * __bfloat162float(k_ptr[lane + e * 32]);
            }
        }
        dot = warp_reduce_sum(dot);

        float new_m = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float exp_cur = expf(dot - new_m);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                acc[e] = acc[e] * exp_old + exp_cur * __bfloat162float(v_ptr[lane + e * 32]);
            }
        }
        m_w = new_m;
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems) {
            s_acc[wid][lane + e * 32] = acc[e];
        }
    }
    __syncthreads();

    if (wid == 0) {
        float g_m = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        }
        float g_l = 0.0f;
        float scales[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            scales[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            g_l += s_l[w] * scales[w];
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        __nv_bfloat16* out_ptr = out + (static_cast<size_t>(q_global) * num_heads + head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                int d = lane + e * 32;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    sum += s_acc[w][d] * scales[w];
                }
                out_ptr[d] = __float2bfloat16(sum * inv_l);
            }
        }
    }
}

int nv_paged_prefill_attention_bf16(
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    void* out_bf16,
    const int32_t* cu_seqlens_q,
    const int32_t* cu_seqlens_k,
    const int32_t* block_tables,
    int num_seqs,
    int total_q,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale,
    NvStream s
) {
    if (num_seqs < 0 || total_q < 0) {
        return set_arg_err("nv_paged_prefill_attention_bf16: negative num_seqs or total_q");
    }
    if (total_q == 0 || num_seqs == 0) return 0;
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
        return set_arg_err("nv_paged_prefill_attention_bf16: invalid num_heads/num_kv_heads");
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim % 32) != 0) {
        return set_arg_err("nv_paged_prefill_attention_bf16: head_dim must be multiple of 32 in (0, 256]");
    }
    if (!q_bf16 || !out_bf16 || !cu_seqlens_q || !cu_seqlens_k) {
        return set_arg_err("nv_paged_prefill_attention_bf16: null required pointer");
    }
    if (block_tables != nullptr) {
        if (!k_cache_bf16 || !v_cache_bf16 || block_size <= 0 || max_blocks_per_seq <= 0) {
            return set_arg_err("nv_paged_prefill_attention_bf16: invalid paged KV arguments");
        }
    } else if (!k_bf16 || !v_bf16) {
        return set_arg_err("nv_paged_prefill_attention_bf16: null contiguous k/v pointer");
    }
    dim3 grid(total_q, num_heads);
    constexpr int NUM_WARPS = 4;
    paged_prefill_attention_bf16_kernel<NUM_WARPS><<<grid, NUM_WARPS * 32, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        cu_seqlens_q,
        cu_seqlens_k,
        block_tables,
        num_seqs,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        softmax_scale
    );
    return set_cuda_err(cudaGetLastError(), "paged_prefill_attention_bf16_kernel");
}

template <int NUM_WARPS>
__global__ void paged_decode_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale
) {
    int seq_idx = blockIdx.x;
    int head = blockIdx.y;
    int ctx_len = context_lens[seq_idx];
    if (ctx_len <= 0) return; // Handles CUDA Graph padded slots

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int elems = head_dim / 32;

    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(seq_idx) * num_heads + head) * head_dim;
    float q_reg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems) {
            q_reg[e] = __bfloat162float(q_ptr[lane + e * 32]) * softmax_scale;
        } else {
            q_reg[e] = 0.0f;
        }
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* bt = block_tables + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    size_t kv_stride_tok = static_cast<size_t>(num_kv_heads) * head_dim;
    size_t kv_head_off = static_cast<size_t>(kv_head) * head_dim;

    for (int ki = wid; ki < ctx_len; ki += NUM_WARPS) {
        int blk_id = bt[ki / block_size];
        size_t slot = static_cast<size_t>(blk_id) * block_size + (ki % block_size);
        const __nv_bfloat16* k_ptr = k_cache + slot * kv_stride_tok + kv_head_off;
        const __nv_bfloat16* v_ptr = v_cache + slot * kv_stride_tok + kv_head_off;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                dot += q_reg[e] * __bfloat162float(k_ptr[lane + e * 32]);
            }
        }
        dot = warp_reduce_sum(dot);

        float new_m = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float exp_cur = expf(dot - new_m);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                acc[e] = acc[e] * exp_old + exp_cur * __bfloat162float(v_ptr[lane + e * 32]);
            }
        }
        m_w = new_m;
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems) {
            s_acc[wid][lane + e * 32] = acc[e];
        }
    }
    __syncthreads();

    if (wid == 0) {
        float g_m = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        }
        float g_l = 0.0f;
        float scales[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            scales[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            g_l += s_l[w] * scales[w];
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        __nv_bfloat16* out_ptr = out + (static_cast<size_t>(seq_idx) * num_heads + head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems) {
                int d = lane + e * 32;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    sum += s_acc[w][d] * scales[w];
                }
                out_ptr[d] = __float2bfloat16(sum * inv_l);
            }
        }
    }
}

int nv_paged_decode_attention_bf16(
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    void* out_bf16,
    const int32_t* context_lens,
    const int32_t* block_tables,
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale,
    NvStream s
) {
    if (batch_size < 0) {
        return set_arg_err("nv_paged_decode_attention_bf16: negative batch_size");
    }
    if (batch_size == 0) return 0;
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
        return set_arg_err("nv_paged_decode_attention_bf16: invalid num_heads/num_kv_heads");
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim % 32) != 0) {
        return set_arg_err("nv_paged_decode_attention_bf16: head_dim must be multiple of 32 in (0, 256]");
    }
    if (block_size <= 0 || max_blocks_per_seq <= 0) {
        return set_arg_err("nv_paged_decode_attention_bf16: block_size and max_blocks_per_seq must be positive");
    }
    if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !out_bf16 || !context_lens || !block_tables) {
        return set_arg_err("nv_paged_decode_attention_bf16: null required pointer");
    }
    dim3 grid(batch_size, num_heads);
    constexpr int NUM_WARPS = 8;
    paged_decode_attention_bf16_kernel<NUM_WARPS><<<grid, NUM_WARPS * 32, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        context_lens,
        block_tables,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        softmax_scale
    );
    return set_cuda_err(cudaGetLastError(), "paged_decode_attention_bf16_kernel");
}

// ============================================================================
// SiLU and Mul, Gather Last Token, Utility Fill/Copy, Sampler
// ============================================================================

__global__ void silu_and_mul_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate_up,
    int intermediate_size
) {
    int row = blockIdx.x;
    const __nv_bfloat16* src = gate_up + static_cast<size_t>(row) * (2 * intermediate_size);
    __nv_bfloat16* dst = out + static_cast<size_t>(row) * intermediate_size;
    for (int i = threadIdx.x; i < intermediate_size; i += blockDim.x) {
        float g = __bfloat162float(src[i]);
        float u = __bfloat162float(src[intermediate_size + i]);
        float silu = g / (1.0f + expf(-g));
        dst[i] = __float2bfloat16(silu * u);
    }
}

int nv_silu_and_mul_bf16(
    void* out_bf16,
    const void* gate_up_bf16,
    int num_tokens,
    int intermediate_size,
    NvStream s
) {
    if (num_tokens == 0) return 0;
    silu_and_mul_bf16_kernel<<<num_tokens, 256, 0, s ? s->stream : nullptr>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(gate_up_bf16),
        intermediate_size
    );
    return set_cuda_err(cudaGetLastError(), "silu_and_mul_bf16_kernel");
}

__global__ void gather_last_tokens_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ cu_seqlens_q,
    int hidden_size
) {
    int seq = blockIdx.x;
    int last_tok = cu_seqlens_q[seq + 1] - 1;
    const __nv_bfloat16* src = hidden + static_cast<size_t>(last_tok) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<size_t>(seq) * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        dst[i] = src[i];
    }
}

int nv_gather_last_tokens_bf16(
    void* out_bf16,
    const void* hidden_bf16,
    const int32_t* cu_seqlens_q,
    int num_seqs,
    int hidden_size,
    NvStream s
) {
    if (num_seqs == 0) return 0;
    gather_last_tokens_bf16_kernel<<<num_seqs, 256, 0, s ? s->stream : nullptr>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(hidden_bf16),
        cu_seqlens_q,
        hidden_size
    );
    return set_cuda_err(cudaGetLastError(), "gather_last_tokens_bf16_kernel");
}

__global__ void fill_i32_kernel(int32_t* ptr, int32_t value, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ptr[i] = value;
}

int nv_fill_i32(int32_t* ptr, int32_t value, int count, NvStream s) {
    if (count == 0) return 0;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    fill_i32_kernel<<<blocks, threads, 0, s ? s->stream : nullptr>>>(ptr, value, count);
    return set_cuda_err(cudaGetLastError(), "fill_i32_kernel");
}

__global__ void copy_2d_i32_kernel(
    int32_t* dst, int dst_stride,
    const int32_t* src, int src_stride,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[r * dst_stride + c] = src[r * src_stride + c];
    }
}

int nv_copy_2d_i32(
    int32_t* dst,
    int dst_stride,
    const int32_t* src,
    int src_stride,
    int rows,
    int cols,
    NvStream s
) {
    int total = rows * cols;
    if (total == 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    copy_2d_i32_kernel<<<blocks, threads, 0, s ? s->stream : nullptr>>>(
        dst, dst_stride, src, src_stride, rows, cols
    );
    return set_cuda_err(cudaGetLastError(), "copy_2d_i32_kernel");
}

__device__ __forceinline__ double hash_uniform_open01(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    // 52-bit uniform in (0, 1): IEEE 754 double has 53-bit significand, so
    // (double(r) + 0.5) is exact for all r in [0, 2^52 - 1] and u is strictly in (0, 1).
    uint64_t r = z >> 12;
    return (static_cast<double>(r) + 0.5) * (1.0 / 4503599627370496.0);
}

__global__ void sample_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temperatures,
    int32_t* __restrict__ out_tokens,
    int vocab_size,
    uint64_t rng_seed
) {
    int row = blockIdx.x;
    const __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vocab_size;
    float temp = temperatures ? temperatures[row] : 0.0f;
    bool greedy = (temp <= 0.0f);

    float best_val = -INFINITY;
    int best_idx = 0;

    if (greedy) {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = __bfloat162float(row_ptr[i]);
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
    } else {
        // Gumbel-max trick: argmax_i (logit_i / T - log(-log(u_i))) is exact categorical sampling!
        float inv_temp = 1.0f / temp;
        uint64_t row_seed = rng_seed ^ (static_cast<uint64_t>(row) * 0xd6e8feb86659fd93ULL);
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            double u = hash_uniform_open01(row_seed, static_cast<uint64_t>(i));
            float gumbel = static_cast<float>(-log(-log(u)));
            float v = __bfloat162float(row_ptr[i]) * inv_temp + gumbel;
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[threadIdx.x] = best_val;
    s_idx[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float v_other = s_val[threadIdx.x + stride];
            int i_other = s_idx[threadIdx.x + stride];
            if (v_other > s_val[threadIdx.x] ||
                (v_other == s_val[threadIdx.x] && i_other < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v_other;
                s_idx[threadIdx.x] = i_other;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_tokens[row] = s_idx[0];
    }
}

int nv_sample_bf16(
    const void* logits_bf16,
    const float* temperatures,
    int32_t* out_tokens,
    int batch_size,
    int vocab_size,
    uint64_t rng_seed,
    NvStream s
) {
    if (batch_size < 0) return set_arg_err("nv_sample_bf16: negative batch_size");
    if (batch_size == 0) return 0;
    if (vocab_size <= 0 || !logits_bf16 || !out_tokens) {
        return set_arg_err("nv_sample_bf16: invalid vocab_size or null pointer");
    }
    sample_bf16_kernel<<<batch_size, 256, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16),
        temperatures,
        out_tokens,
        vocab_size,
        rng_seed
    );
    return set_cuda_err(cudaGetLastError(), "sample_bf16_kernel");
}

__global__ void transpose_gathered_logits_kernel(
    const __nv_bfloat16* __restrict__ gathered,
    __nv_bfloat16* __restrict__ out,
    int world_size,
    int batch_size,
    int vocab_part
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(world_size) * batch_size * vocab_part;
    if (idx < total) {
        int v = static_cast<int>(idx % vocab_part);
        size_t tmp = idx / vocab_part;
        int b = static_cast<int>(tmp % batch_size);
        int r = static_cast<int>(tmp / batch_size);
        size_t out_idx = (static_cast<size_t>(b) * world_size + r) * vocab_part + v;
        out[out_idx] = gathered[idx];
    }
}

int nv_transpose_gathered_logits_bf16(
    const void* gathered_bf16,
    void* out_bf16,
    int world_size,
    int batch_size,
    int vocab_part,
    NvStream s
) {
    size_t total = static_cast<size_t>(world_size) * batch_size * vocab_part;
    if (total == 0) return 0;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    transpose_gathered_logits_kernel<<<blocks, threads, 0, s ? s->stream : nullptr>>>(
        static_cast<const __nv_bfloat16*>(gathered_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        world_size,
        batch_size,
        vocab_part
    );
    return set_cuda_err(cudaGetLastError(), "transpose_gathered_logits_kernel");
}

// ============================================================================
// Phase 3: NCCL Collectives
// ============================================================================

#ifdef NANOVLLM_HAS_NCCL
#include <nccl.h>

struct NvNcclOpaque {
    ncclComm_t comm;
};

static int set_nccl_err(ncclResult_t res, const char* ctx) {
    if (res == ncclSuccess) return 0;
    std::snprintf(g_last_error, sizeof(g_last_error), "%s: %s", ctx, ncclGetErrorString(res));
    return static_cast<int>(res);
}

int nv_nccl_available(void) { return 1; }

int nv_nccl_get_unique_id(uint8_t out_id_128[128]) {
    ncclUniqueId uid{};
    ncclResult_t res = ncclGetUniqueId(&uid);
    if (res != ncclSuccess) return set_nccl_err(res, "ncclGetUniqueId");
    static_assert(sizeof(ncclUniqueId) == 128, "Expected 128-byte ncclUniqueId");
    std::memcpy(out_id_128, &uid, 128);
    return 0;
}

int nv_nccl_comm_init_rank(NvNccl* out, int world_size, const uint8_t id_128[128], int rank) {
    ncclUniqueId uid{};
    std::memcpy(&uid, id_128, 128);
    auto* c = new NvNcclOpaque{};
    ncclResult_t res = ncclCommInitRank(&c->comm, world_size, uid, rank);
    if (res != ncclSuccess) {
        delete c;
        return set_nccl_err(res, "ncclCommInitRank");
    }
    *out = c;
    return 0;
}

int nv_nccl_comm_destroy(NvNccl c) {
    if (!c) return 0;
    ncclResult_t res = ncclCommDestroy(c->comm);
    delete c;
    return set_nccl_err(res, "ncclCommDestroy");
}

int nv_nccl_all_reduce_bf16(NvNccl c, void* buf_bf16, size_t count, NvStream s) {
    if (!c || (!buf_bf16 && count > 0)) {
        return set_arg_err("nv_nccl_all_reduce_bf16: null comm or buffer");
    }
    return set_nccl_err(
        ncclAllReduce(buf_bf16, buf_bf16, count, ncclBfloat16, ncclSum, c->comm, s ? s->stream : nullptr),
        "ncclAllReduce"
    );
}

int nv_nccl_all_reduce_min_i64(NvNccl c, int64_t* buf_i64, size_t count, NvStream s) {
    if (!c || (!buf_i64 && count > 0)) {
        return set_arg_err("nv_nccl_all_reduce_min_i64: null comm or buffer");
    }
    return set_nccl_err(
        ncclAllReduce(buf_i64, buf_i64, count, ncclInt64, ncclMin, c->comm, s ? s->stream : nullptr),
        "ncclAllReduce(min_i64)"
    );
}

int nv_nccl_all_gather_bf16(
    NvNccl c,
    const void* send_bf16,
    void* recv_bf16,
    size_t send_count,
    NvStream s
) {
    if (!c || ((!send_bf16 || !recv_bf16) && send_count > 0)) {
        return set_arg_err("nv_nccl_all_gather_bf16: null comm or buffer");
    }
    return set_nccl_err(
        ncclAllGather(send_bf16, recv_bf16, send_count, ncclBfloat16, c->comm, s ? s->stream : nullptr),
        "ncclAllGather"
    );
}
#else
int nv_nccl_available(void) { return 0; }
int nv_nccl_get_unique_id(uint8_t[128]) { std::snprintf(g_last_error, sizeof(g_last_error), "NCCL not compiled"); return -1; }
int nv_nccl_comm_init_rank(NvNccl*, int, const uint8_t[128], int) { std::snprintf(g_last_error, sizeof(g_last_error), "NCCL not compiled"); return -1; }
int nv_nccl_comm_destroy(NvNccl) { return 0; }
int nv_nccl_all_reduce_bf16(NvNccl, void*, size_t, NvStream) { std::snprintf(g_last_error, sizeof(g_last_error), "NCCL not compiled"); return -1; }
int nv_nccl_all_reduce_min_i64(NvNccl, int64_t*, size_t, NvStream) { std::snprintf(g_last_error, sizeof(g_last_error), "NCCL not compiled"); return -1; }
int nv_nccl_all_gather_bf16(NvNccl, const void*, void*, size_t, NvStream) { std::snprintf(g_last_error, sizeof(g_last_error), "NCCL not compiled"); return -1; }
#endif
