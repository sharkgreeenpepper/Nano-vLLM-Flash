#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NvStreamOpaque* NvStream;
typedef struct NvCublasLtOpaque* NvCublasLt;
typedef struct NvGraphOpaque* NvGraph;
typedef struct NvNcclOpaque* NvNccl;

// ---------- Device & Memory ----------
int nv_set_device(int device);
int nv_device_count(int* count);
int nv_mem_get_info(size_t* free_bytes, size_t* total_bytes);
int nv_device_synchronize(void);

int nv_malloc(void** ptr, size_t bytes);
int nv_free(void* ptr);
int nv_malloc_host(void** ptr, size_t bytes);
int nv_free_host(void* ptr);
int nv_memset_async(void* ptr, int value, size_t bytes, NvStream stream);
int nv_memcpy_h2d_async(void* dst, const void* src, size_t bytes, NvStream stream);
int nv_memcpy_d2h_async(void* dst, const void* src, size_t bytes, NvStream stream);
int nv_memcpy_d2d_async(void* dst, const void* src, size_t bytes, NvStream stream);

// ---------- Stream ----------
int nv_stream_create(NvStream* out);
int nv_stream_destroy(NvStream stream);
int nv_stream_synchronize(NvStream stream);

// ---------- CUDA Graph ----------
int nv_graph_begin_capture(NvStream stream);
int nv_graph_end_capture(NvStream stream, NvGraph* out_graph);
int nv_graph_launch(NvGraph graph, NvStream stream);
int nv_graph_destroy(NvGraph graph);

// ---------- cuBLASLt BF16 GEMM ----------
int nv_cublaslt_create(NvCublasLt* out, size_t workspace_bytes);
int nv_cublaslt_destroy(NvCublasLt handle);

// Row-major: D[m, n] = A[m, k] @ B[n, k]^T + optional bias[n] (all BF16)
int nv_cublaslt_gemm_bf16(
    NvCublasLt handle,
    const void* a_bf16,
    const void* b_bf16,
    const void* bias_bf16, // nullable
    void* d_bf16,
    int m,
    int n,
    int k,
    NvStream stream
);

// ---------- Custom BF16 Transformer Kernels ----------
int nv_embedding_bf16(
    void* out_bf16,          // [num_tokens, hidden_size]
    const int64_t* input_ids,// [num_tokens]
    const void* weight_bf16, // [vocab_partition, hidden_size]
    int num_tokens,
    int hidden_size,
    int64_t vocab_start,
    int64_t vocab_end,
    NvStream stream
);

int nv_rms_norm_bf16(
    void* out_bf16,          // [num_rows, hidden_size]
    const void* x_bf16,      // [num_rows, hidden_size]
    const void* weight_bf16, // [hidden_size]
    int num_rows,
    int hidden_size,
    float eps,
    NvStream stream
);

int nv_add_rms_norm_bf16(
    void* out_bf16,          // [num_rows, hidden_size]
    void* residual_bf16,     // [num_rows, hidden_size] (in-place: residual = x + residual)
    const void* x_bf16,      // [num_rows, hidden_size]
    const void* weight_bf16, // [hidden_size]
    int num_rows,
    int hidden_size,
    float eps,
    NvStream stream
);

int nv_split_qkv_bf16(
    const void* qkv_bf16, // [num_tokens, q_dim + 2 * kv_dim]
    void* q_bf16,         // [num_tokens, q_dim]
    void* k_bf16,         // [num_tokens, kv_dim]
    void* v_bf16,         // [num_tokens, kv_dim]
    int num_tokens,
    int q_dim,
    int kv_dim,
    NvStream stream
);

int nv_rope_build_cache(
    float* cos_sin_cache, // [max_pos, head_dim]
    int max_pos,
    int head_dim,
    double rope_theta,
    NvStream stream
);

int nv_apply_rope_bf16(
    const int64_t* positions,   // [num_tokens]
    void* q_bf16,               // [num_tokens, num_heads, head_dim] (in-place)
    void* k_bf16,               // [num_tokens, num_kv_heads, head_dim] (in-place)
    const float* cos_sin_cache, // [max_pos, head_dim]
    int num_tokens,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    NvStream stream
);

int nv_store_kvcache_bf16(
    const void* k_bf16,         // [num_tokens, kv_dim]
    const void* v_bf16,         // [num_tokens, kv_dim]
    void* k_cache_bf16,         // [num_slots, kv_dim]
    void* v_cache_bf16,         // [num_slots, kv_dim]
    const int32_t* slot_mapping,// [num_tokens]
    int num_tokens,
    int kv_dim,
    NvStream stream
);

int nv_paged_prefill_attention_bf16(
    const void* q_bf16,          // [total_q, num_heads, head_dim]
    const void* k_bf16,          // contiguous K if block_tables == NULL
    const void* v_bf16,          // contiguous V if block_tables == NULL
    const void* k_cache_bf16,    // paged K cache [num_blocks * block_size, num_kv_heads, head_dim]
    const void* v_cache_bf16,    // paged V cache
    void* out_bf16,              // [total_q, num_heads, head_dim]
    const int32_t* cu_seqlens_q, // [num_seqs + 1]
    const int32_t* cu_seqlens_k, // [num_seqs + 1]
    const int32_t* block_tables, // [num_seqs, max_blocks_per_seq] or NULL
    int num_seqs,
    int total_q,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale,
    NvStream stream
);

int nv_paged_decode_attention_bf16(
    const void* q_bf16,          // [batch_size, num_heads, head_dim]
    const void* k_cache_bf16,    // [num_blocks * block_size, num_kv_heads, head_dim]
    const void* v_cache_bf16,
    void* out_bf16,              // [batch_size, num_heads, head_dim]
    const int32_t* context_lens, // [batch_size]
    const int32_t* block_tables, // [batch_size, max_blocks_per_seq]
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float softmax_scale,
    NvStream stream
);

int nv_silu_and_mul_bf16(
    void* out_bf16,          // [num_tokens, intermediate_size]
    const void* gate_up_bf16,// [num_tokens, 2 * intermediate_size]
    int num_tokens,
    int intermediate_size,
    NvStream stream
);

int nv_gather_last_tokens_bf16(
    void* out_bf16,              // [num_seqs, hidden_size]
    const void* hidden_bf16,     // [total_tokens, hidden_size]
    const int32_t* cu_seqlens_q, // [num_seqs + 1]
    int num_seqs,
    int hidden_size,
    NvStream stream
);

int nv_fill_i32(int32_t* ptr, int32_t value, int count, NvStream stream);

int nv_copy_2d_i32(
    int32_t* dst,
    int dst_stride,
    const int32_t* src,
    int src_stride,
    int rows,
    int cols,
    NvStream stream
);

int nv_sample_bf16(
    const void* logits_bf16,   // [batch_size, vocab_size]
    const float* temperatures, // [batch_size] or NULL for pure greedy
    int32_t* out_tokens,       // [batch_size]
    int batch_size,
    int vocab_size,
    uint64_t rng_seed,
    NvStream stream
);

// ---------- Phase 3: NCCL Tensor Parallel Collectives ----------
int nv_nccl_available(void);
int nv_nccl_get_unique_id(uint8_t out_id_128[128]);
int nv_nccl_comm_init_rank(NvNccl* out, int world_size, const uint8_t id_128[128], int rank);
int nv_nccl_comm_destroy(NvNccl comm);
int nv_nccl_all_reduce_bf16(NvNccl comm, void* buf_bf16, size_t count, NvStream stream);
int nv_nccl_all_reduce_min_i64(NvNccl comm, int64_t* buf_i64, size_t count, NvStream stream);
int nv_nccl_all_gather_bf16(
    NvNccl comm,
    const void* send_bf16,
    void* recv_bf16,
    size_t send_count,
    NvStream stream
);
// Reorder [world_size, batch_size, vocab_part] -> [batch_size, world_size * vocab_part]
int nv_transpose_gathered_logits_bf16(
    const void* gathered_bf16,
    void* out_bf16,
    int world_size,
    int batch_size,
    int vocab_part,
    NvStream stream
);

const char* nv_last_error_string(void);

#ifdef __cplusplus
}
#endif
