use anyhow::{bail, Result};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::marker::PhantomData;
use std::ptr;

#[repr(C)]
pub struct NvStreamOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NvCublasLtOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NvGraphOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NvNcclOpaque {
    _private: [u8; 0],
}

pub type NvStream = *mut NvStreamOpaque;
pub type NvCublasLt = *mut NvCublasLtOpaque;
pub type NvGraph = *mut NvGraphOpaque;
pub type NvNccl = *mut NvNcclOpaque;

extern "C" {
    pub fn nv_set_device(device: c_int) -> c_int;
    pub fn nv_device_count(count: *mut c_int) -> c_int;
    pub fn nv_mem_get_info(free_bytes: *mut usize, total_bytes: *mut usize) -> c_int;
    pub fn nv_device_synchronize() -> c_int;

    pub fn nv_malloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn nv_free(ptr: *mut c_void) -> c_int;
    pub fn nv_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn nv_free_host(ptr: *mut c_void) -> c_int;
    pub fn nv_memset_async(ptr: *mut c_void, value: c_int, bytes: usize, stream: NvStream) -> c_int;
    pub fn nv_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: NvStream,
    ) -> c_int;
    pub fn nv_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: NvStream,
    ) -> c_int;
    pub fn nv_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_stream_create(out: *mut NvStream) -> c_int;
    pub fn nv_stream_destroy(stream: NvStream) -> c_int;
    pub fn nv_stream_synchronize(stream: NvStream) -> c_int;

    pub fn nv_graph_begin_capture(stream: NvStream) -> c_int;
    pub fn nv_graph_end_capture(stream: NvStream, out_graph: *mut NvGraph) -> c_int;
    pub fn nv_graph_launch(graph: NvGraph, stream: NvStream) -> c_int;
    pub fn nv_graph_destroy(graph: NvGraph) -> c_int;

    pub fn nv_cublaslt_create(out: *mut NvCublasLt, workspace_bytes: usize) -> c_int;
    pub fn nv_cublaslt_destroy(handle: NvCublasLt) -> c_int;
    pub fn nv_cublaslt_gemm_bf16(
        handle: NvCublasLt,
        a_bf16: *const c_void,
        b_bf16: *const c_void,
        bias_bf16: *const c_void,
        d_bf16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_embedding_bf16(
        out_bf16: *mut c_void,
        input_ids: *const i64,
        weight_bf16: *const c_void,
        num_tokens: c_int,
        hidden_size: c_int,
        vocab_start: i64,
        vocab_end: i64,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_rms_norm_bf16(
        out_bf16: *mut c_void,
        x_bf16: *const c_void,
        weight_bf16: *const c_void,
        num_rows: c_int,
        hidden_size: c_int,
        eps: f32,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_add_rms_norm_bf16(
        out_bf16: *mut c_void,
        residual_bf16: *mut c_void,
        x_bf16: *const c_void,
        weight_bf16: *const c_void,
        num_rows: c_int,
        hidden_size: c_int,
        eps: f32,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_split_qkv_bf16(
        qkv_bf16: *const c_void,
        q_bf16: *mut c_void,
        k_bf16: *mut c_void,
        v_bf16: *mut c_void,
        num_tokens: c_int,
        q_dim: c_int,
        kv_dim: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_rope_build_cache(
        cos_sin_cache: *mut f32,
        max_pos: c_int,
        head_dim: c_int,
        rope_theta: f64,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_apply_rope_bf16(
        positions: *const i64,
        q_bf16: *mut c_void,
        k_bf16: *mut c_void,
        cos_sin_cache: *const f32,
        num_tokens: c_int,
        num_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_store_kvcache_bf16(
        k_bf16: *const c_void,
        v_bf16: *const c_void,
        k_cache_bf16: *mut c_void,
        v_cache_bf16: *mut c_void,
        slot_mapping: *const i32,
        num_tokens: c_int,
        kv_dim: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_paged_prefill_attention_bf16(
        q_bf16: *const c_void,
        k_bf16: *const c_void,
        v_bf16: *const c_void,
        k_cache_bf16: *const c_void,
        v_cache_bf16: *const c_void,
        out_bf16: *mut c_void,
        cu_seqlens_q: *const i32,
        cu_seqlens_k: *const i32,
        block_tables: *const i32,
        num_seqs: c_int,
        total_q: c_int,
        num_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        block_size: c_int,
        max_blocks_per_seq: c_int,
        softmax_scale: f32,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_paged_decode_attention_bf16(
        q_bf16: *const c_void,
        k_cache_bf16: *const c_void,
        v_cache_bf16: *const c_void,
        out_bf16: *mut c_void,
        context_lens: *const i32,
        block_tables: *const i32,
        batch_size: c_int,
        num_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        block_size: c_int,
        max_blocks_per_seq: c_int,
        softmax_scale: f32,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_silu_and_mul_bf16(
        out_bf16: *mut c_void,
        gate_up_bf16: *const c_void,
        num_tokens: c_int,
        intermediate_size: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_gather_last_tokens_bf16(
        out_bf16: *mut c_void,
        hidden_bf16: *const c_void,
        cu_seqlens_q: *const i32,
        num_seqs: c_int,
        hidden_size: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_fill_i32(ptr: *mut i32, value: i32, count: c_int, stream: NvStream) -> c_int;

    pub fn nv_copy_2d_i32(
        dst: *mut i32,
        dst_stride: c_int,
        src: *const i32,
        src_stride: c_int,
        rows: c_int,
        cols: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_sample_bf16(
        logits_bf16: *const c_void,
        temperatures: *const f32,
        out_tokens: *mut i32,
        batch_size: c_int,
        vocab_size: c_int,
        rng_seed: u64,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_nccl_available() -> c_int;
    pub fn nv_nccl_get_unique_id(out_id_128: *mut u8) -> c_int;
    pub fn nv_nccl_comm_init_rank(
        out: *mut NvNccl,
        world_size: c_int,
        id_128: *const u8,
        rank: c_int,
    ) -> c_int;
    pub fn nv_nccl_comm_destroy(comm: NvNccl) -> c_int;
    pub fn nv_nccl_all_reduce_bf16(
        comm: NvNccl,
        buf_bf16: *mut c_void,
        count: usize,
        stream: NvStream,
    ) -> c_int;
    pub fn nv_nccl_all_reduce_min_i64(
        comm: NvNccl,
        buf_i64: *mut i64,
        count: usize,
        stream: NvStream,
    ) -> c_int;
    pub fn nv_nccl_all_gather_bf16(
        comm: NvNccl,
        send_bf16: *const c_void,
        recv_bf16: *mut c_void,
        send_count: usize,
        stream: NvStream,
    ) -> c_int;
    pub fn nv_transpose_gathered_logits_bf16(
        gathered_bf16: *const c_void,
        out_bf16: *mut c_void,
        world_size: c_int,
        batch_size: c_int,
        vocab_part: c_int,
        stream: NvStream,
    ) -> c_int;

    pub fn nv_last_error_string() -> *const c_char;
}

pub fn check(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let detail = unsafe {
        let p = nv_last_error_string();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{ctx} failed (code={code}): {detail}");
}

// ---------- RAII Safe Wrappers ----------

pub struct CudaStream {
    raw: NvStream,
}

unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw = ptr::null_mut();
        check(unsafe { nv_stream_create(&mut raw) }, "nv_stream_create")?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> NvStream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        check(
            unsafe { nv_stream_synchronize(self.raw) },
            "nv_stream_synchronize",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        unsafe {
            let _ = nv_stream_destroy(self.raw);
        }
    }
}

pub struct CublasLt {
    raw: NvCublasLt,
}

unsafe impl Send for CublasLt {}

impl CublasLt {
    pub fn new(workspace_bytes: usize) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check(
            unsafe { nv_cublaslt_create(&mut raw, workspace_bytes) },
            "nv_cublaslt_create",
        )?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> NvCublasLt {
        self.raw
    }

    /// # Safety
    /// All non-null device pointers (`a`, `b`, optional `bias`, `d`) must be valid GPU allocations
    /// of sufficient size for `(m, n, k)` BF16 elements for the duration of the kernel on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check(
            nv_cublaslt_gemm_bf16(
                self.raw,
                a,
                b,
                bias,
                d,
                m as c_int,
                n as c_int,
                k as c_int,
                stream.raw(),
            ),
            "nv_cublaslt_gemm_bf16",
        )
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        unsafe {
            let _ = nv_cublaslt_destroy(self.raw);
        }
    }
}

pub struct CudaGraph {
    raw: NvGraph,
}

unsafe impl Send for CudaGraph {}

impl CudaGraph {
    pub fn capture<F>(stream: &CudaStream, f: F) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        struct CaptureGuard<'a> {
            stream: &'a CudaStream,
            active: bool,
        }
        impl Drop for CaptureGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let mut raw = ptr::null_mut();
                    let code = unsafe { nv_graph_end_capture(self.stream.raw(), &mut raw) };
                    if code == 0 && !raw.is_null() {
                        unsafe {
                            let _ = nv_graph_destroy(raw);
                        }
                    }
                }
            }
        }

        check(
            unsafe { nv_graph_begin_capture(stream.raw()) },
            "nv_graph_begin_capture",
        )?;
        let mut guard = CaptureGuard {
            stream,
            active: true,
        };
        let res = f();
        guard.active = false;
        let mut raw = ptr::null_mut();
        let end_code = unsafe { nv_graph_end_capture(stream.raw(), &mut raw) };
        if let Err(err) = res {
            if end_code == 0 && !raw.is_null() {
                unsafe {
                    let _ = nv_graph_destroy(raw);
                }
            }
            return Err(err);
        }
        check(end_code, "nv_graph_end_capture")?;
        Ok(Self { raw })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check(
            unsafe { nv_graph_launch(self.raw, stream.raw()) },
            "nv_graph_launch",
        )
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = nv_graph_destroy(self.raw);
        }
    }
}

pub struct NcclComm {
    raw: NvNccl,
}

unsafe impl Send for NcclComm {}

impl NcclComm {
    pub fn available() -> bool {
        unsafe { nv_nccl_available() != 0 }
    }

    pub fn unique_id() -> Result<[u8; 128]> {
        let mut id = [0u8; 128];
        check(
            unsafe { nv_nccl_get_unique_id(id.as_mut_ptr()) },
            "nv_nccl_get_unique_id",
        )?;
        Ok(id)
    }

    pub fn init_rank(world_size: usize, id: &[u8; 128], rank: usize) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check(
            unsafe { nv_nccl_comm_init_rank(&mut raw, world_size as c_int, id.as_ptr(), rank as c_int) },
            "nv_nccl_comm_init_rank",
        )?;
        Ok(Self { raw })
    }

    /// # Safety
    /// `buf` must be a valid device pointer with at least `count` BF16 elements on this rank's device.
    pub unsafe fn all_reduce_bf16(
        &self,
        buf: *mut c_void,
        count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check(
            nv_nccl_all_reduce_bf16(self.raw, buf, count, stream.raw()),
            "nv_nccl_all_reduce_bf16",
        )
    }

    /// # Safety
    /// `buf` must be a valid device pointer with at least `count` `i64` elements on this rank's device.
    pub unsafe fn all_reduce_min_i64(
        &self,
        buf: *mut i64,
        count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check(
            nv_nccl_all_reduce_min_i64(self.raw, buf, count, stream.raw()),
            "nv_nccl_all_reduce_min_i64",
        )
    }

    /// # Safety
    /// `send` must have at least `send_count` BF16 elements and `recv` at least `world_size * send_count`.
    pub unsafe fn all_gather_bf16(
        &self,
        send: *const c_void,
        recv: *mut c_void,
        send_count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        check(
            nv_nccl_all_gather_bf16(self.raw, send, recv, send_count, stream.raw()),
            "nv_nccl_all_gather_bf16",
        )
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        unsafe {
            let _ = nv_nccl_comm_destroy(self.raw);
        }
    }
}

pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        if bytes > 0 {
            check(unsafe { nv_malloc(&mut ptr, bytes) }, "nv_malloc")?;
        }
        Ok(Self { ptr, bytes })
    }

    pub fn zeroed(bytes: usize, stream: &CudaStream) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            buf.memset_async(0, stream)?;
        }
        Ok(buf)
    }

    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }

    #[inline]
    pub fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn byte_offset(&self, offset: usize) -> *mut c_void {
        assert!(offset <= self.bytes);
        unsafe { (self.ptr as *mut u8).add(offset) as *mut c_void }
    }

    pub fn memset_async(&self, value: u8, stream: &CudaStream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        check(
            unsafe { nv_memset_async(self.ptr, value as c_int, self.bytes, stream.raw()) },
            "nv_memset_async",
        )
    }

    /// # Safety
    /// `src` must remain alive and unmodified until `stream` completes the asynchronous H2D copy.
    pub unsafe fn copy_from_host_async(&self, src: &[u8], stream: &CudaStream) -> Result<()> {
        assert!(src.len() <= self.bytes);
        if src.is_empty() {
            return Ok(());
        }
        check(
            nv_memcpy_h2d_async(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            ),
            "nv_memcpy_h2d_async",
        )
    }

    /// # Safety
    /// `src` must remain alive and unmodified until `stream` completes the asynchronous H2D copy.
    pub unsafe fn copy_from_host_offset_async(
        &self,
        dst_byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = dst_byte_offset
            .checked_add(src.len())
            .expect("dst_byte_offset + src.len() overflow");
        assert!(end <= self.bytes);
        if src.is_empty() {
            return Ok(());
        }
        check(
            nv_memcpy_h2d_async(
                self.byte_offset(dst_byte_offset),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            ),
            "nv_memcpy_h2d_async",
        )
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = nv_free(self.ptr);
            }
        }
    }
}

/// Marker trait for non-ZST plain-old-data types where an all-zero bit pattern is valid.
///
/// # Safety
/// Every all-zero bit pattern must represent a valid value of `Self`, and `Self` must not be a ZST.
pub unsafe trait ZeroablePod: Copy {}

unsafe impl ZeroablePod for u8 {}
unsafe impl ZeroablePod for u16 {}
unsafe impl ZeroablePod for u32 {}
unsafe impl ZeroablePod for u64 {}
unsafe impl ZeroablePod for i8 {}
unsafe impl ZeroablePod for i16 {}
unsafe impl ZeroablePod for i32 {}
unsafe impl ZeroablePod for i64 {}
unsafe impl ZeroablePod for f32 {}
unsafe impl ZeroablePod for f64 {}

/// Persistent page-locked host buffer for zero-allocation async H2D/D2H transfers.
pub struct PinnedBuf<T: ZeroablePod> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: ZeroablePod + Send> Send for PinnedBuf<T> {}

impl<T: ZeroablePod> PinnedBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            bail!("PinnedBuf does not support zero-sized types");
        }
        let bytes = len
            .checked_mul(elem_size)
            .ok_or_else(|| anyhow::anyhow!("PinnedBuf allocation size overflow"))?;
        let mut raw = ptr::null_mut();
        if bytes > 0 {
            check(unsafe { nv_malloc_host(&mut raw, bytes) }, "nv_malloc_host")?;
            // Zero-initialize so `as_slice()` / `as_mut_slice()` never expose uninitialized memory.
            unsafe {
                ptr::write_bytes(raw as *mut u8, 0, bytes);
            }
        }
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    /// # Safety
    /// Caller must ensure this `PinnedBuf` is not dropped or mutated before `stream` finishes the H2D DMA.
    pub unsafe fn copy_to_device_async(
        &self,
        count: usize,
        dst: &DeviceBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        assert!(count <= self.len);
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("copy_to_device_async byte count overflow");
        assert!(bytes <= dst.bytes());
        if bytes == 0 {
            return Ok(());
        }
        check(
            nv_memcpy_h2d_async(dst.ptr(), self.ptr as *const c_void, bytes, stream.raw()),
            "nv_memcpy_h2d_async(pinned)",
        )
    }

    /// # Safety
    /// Caller must synchronize `stream` before reading from this `PinnedBuf`, and must not drop it before DMA finishes.
    pub unsafe fn copy_from_device_async(
        &mut self,
        count: usize,
        src: &DeviceBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        assert!(count <= self.len);
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("copy_from_device_async byte count overflow");
        assert!(bytes <= src.bytes());
        if bytes == 0 {
            return Ok(());
        }
        check(
            nv_memcpy_d2h_async(self.ptr as *mut c_void, src.ptr(), bytes, stream.raw()),
            "nv_memcpy_d2h_async(pinned)",
        )
    }
}

impl<T: ZeroablePod> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = nv_free_host(self.ptr as *mut c_void);
            }
        }
    }
}
