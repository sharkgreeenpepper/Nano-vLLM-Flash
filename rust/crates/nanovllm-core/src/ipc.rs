//! Zero-copy binary POSIX shared-memory IPC for Tensor Parallel workers.
//!
//! Replaces Python's `pickle.dumps` + `SharedMemory` + `multiprocessing.Event`
//! with a fixed-layout binary ring/slot over `shm_open` + `mmap` and atomic
//! generation counters (zero heap serialization, zero GIL, sub-microsecond wakeup).

use anyhow::{bail, Context, Result};
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SHM_MAGIC: u64 = 0x4E56_4C4C_4D5F_4950; // "NVLLM_IP"
pub const MAX_TP_RANKS: usize = 8;
pub const SHM_CAPACITY_BYTES: usize = 4 * 1024 * 1024; // 4 MiB fixed payload buffer

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpCommandKind {
    RunPrefill = 1,
    RunDecode = 2,
    Exit = 3,
}

#[repr(C)]
struct ShmHeader {
    magic: u64,
    generation: AtomicU64,
    cmd_kind: u32,
    num_seqs: u32,
    num_tokens: u32,
    max_seqlen_q: u32,
    max_seqlen_k: u32,
    max_blocks_per_seq: u32,
    payload_bytes: u32,
    _pad: u32,
    worker_done: [AtomicU64; MAX_TP_RANKS],
}

/// Compact, zero-pickle binary batch payload written directly into shared memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpBatchPayload {
    pub kind: TpCommandKind,
    pub num_seqs: u32,
    pub num_tokens: u32,
    pub max_seqlen_q: u32,
    pub max_seqlen_k: u32,
    pub max_blocks_per_seq: u32,
    pub input_ids: Vec<i64>,
    pub positions: Vec<i64>,
    pub slot_mapping: Vec<i32>,
    pub cu_seqlens_q: Vec<i32>,
    pub cu_seqlens_k: Vec<i32>,
    pub context_lens: Vec<i32>,
    pub block_tables: Vec<i32>,
}

impl TpBatchPayload {
    pub fn exit() -> Self {
        Self {
            kind: TpCommandKind::Exit,
            num_seqs: 0,
            num_tokens: 0,
            max_seqlen_q: 0,
            max_seqlen_k: 0,
            max_blocks_per_seq: 0,
            input_ids: Vec::new(),
            positions: Vec::new(),
            slot_mapping: Vec::new(),
            cu_seqlens_q: Vec::new(),
            cu_seqlens_k: Vec::new(),
            context_lens: Vec::new(),
            block_tables: Vec::new(),
        }
    }

    fn encode_into(&self, dst: &mut [u8]) -> Result<usize> {
        let mut cursor = 0usize;
        let write_u32 = |buf: &mut [u8], pos: &mut usize, v: u32| -> Result<()> {
            if *pos + 4 > buf.len() {
                bail!("TP SHM payload overflow");
            }
            buf[*pos..*pos + 4].copy_from_slice(&v.to_le_bytes());
            *pos += 4;
            Ok(())
        };
        let write_i64_slice = |buf: &mut [u8], pos: &mut usize, slice: &[i64]| -> Result<()> {
            write_u32(buf, pos, slice.len() as u32)?;
            let bytes = slice.len() * 8;
            if *pos + bytes > buf.len() {
                bail!("TP SHM payload overflow");
            }
            // SAFETY: i64 slice viewed as little-endian bytes on x86_64/arm64 Linux.
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, bytes) };
            buf[*pos..*pos + bytes].copy_from_slice(raw);
            *pos += bytes;
            Ok(())
        };
        let write_i32_slice = |buf: &mut [u8], pos: &mut usize, slice: &[i32]| -> Result<()> {
            write_u32(buf, pos, slice.len() as u32)?;
            let bytes = slice.len() * 4;
            if *pos + bytes > buf.len() {
                bail!("TP SHM payload overflow");
            }
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, bytes) };
            buf[*pos..*pos + bytes].copy_from_slice(raw);
            *pos += bytes;
            Ok(())
        };

        write_i64_slice(dst, &mut cursor, &self.input_ids)?;
        write_i64_slice(dst, &mut cursor, &self.positions)?;
        write_i32_slice(dst, &mut cursor, &self.slot_mapping)?;
        write_i32_slice(dst, &mut cursor, &self.cu_seqlens_q)?;
        write_i32_slice(dst, &mut cursor, &self.cu_seqlens_k)?;
        write_i32_slice(dst, &mut cursor, &self.context_lens)?;
        write_i32_slice(dst, &mut cursor, &self.block_tables)?;
        Ok(cursor)
    }

    fn decode_from(hdr: &ShmHeader, src: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let read_u32 = |buf: &[u8], pos: &mut usize| -> Result<u32> {
            if *pos + 4 > buf.len() {
                bail!("TP SHM payload truncated");
            }
            let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };
        let read_i64_vec = |buf: &[u8], pos: &mut usize| -> Result<Vec<i64>> {
            let len = read_u32(buf, pos)? as usize;
            let bytes = len * 8;
            if *pos + bytes > buf.len() {
                bail!("TP SHM payload truncated");
            }
            let mut out = vec![0i64; len];
            unsafe {
                ptr::copy_nonoverlapping(buf.as_ptr().add(*pos), out.as_mut_ptr() as *mut u8, bytes);
            }
            *pos += bytes;
            Ok(out)
        };
        let read_i32_vec = |buf: &[u8], pos: &mut usize| -> Result<Vec<i32>> {
            let len = read_u32(buf, pos)? as usize;
            let bytes = len * 4;
            if *pos + bytes > buf.len() {
                bail!("TP SHM payload truncated");
            }
            let mut out = vec![0i32; len];
            unsafe {
                ptr::copy_nonoverlapping(buf.as_ptr().add(*pos), out.as_mut_ptr() as *mut u8, bytes);
            }
            *pos += bytes;
            Ok(out)
        };

        let kind = match hdr.cmd_kind {
            1 => TpCommandKind::RunPrefill,
            2 => TpCommandKind::RunDecode,
            3 => TpCommandKind::Exit,
            other => bail!("Unknown TP command kind {other}"),
        };

        let input_ids = read_i64_vec(src, &mut cursor)?;
        let positions = read_i64_vec(src, &mut cursor)?;
        let slot_mapping = read_i32_vec(src, &mut cursor)?;
        let cu_seqlens_q = read_i32_vec(src, &mut cursor)?;
        let cu_seqlens_k = read_i32_vec(src, &mut cursor)?;
        let context_lens = read_i32_vec(src, &mut cursor)?;
        let block_tables = read_i32_vec(src, &mut cursor)?;

        Ok(Self {
            kind,
            num_seqs: hdr.num_seqs,
            num_tokens: hdr.num_tokens,
            max_seqlen_q: hdr.max_seqlen_q,
            max_seqlen_k: hdr.max_seqlen_k,
            max_blocks_per_seq: hdr.max_blocks_per_seq,
            input_ids,
            positions,
            slot_mapping,
            cu_seqlens_q,
            cu_seqlens_k,
            context_lens,
            block_tables,
        })
    }
}

pub struct ShmChannel {
    name: CString,
    ptr: *mut u8,
    size: usize,
    owner: bool,
    rank: usize,
    world_size: usize,
    last_gen: u64,
}

unsafe impl Send for ShmChannel {}

impl ShmChannel {
    pub fn create(name: &str, world_size: usize) -> Result<Self> {
        if !(1..=MAX_TP_RANKS).contains(&world_size) {
            bail!("world_size must be in 1..={MAX_TP_RANKS}");
        }
        let shm_name = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{name}")
        };
        let c_name = CString::new(shm_name)?;
        let size = std::mem::size_of::<ShmHeader>() + SHM_CAPACITY_BYTES;

        let fd = unsafe {
            libc::shm_unlink(c_name.as_ptr());
            libc::shm_open(
                c_name.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o600,
            )
        };
        if fd < 0 {
            bail!(
                "shm_open create failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let trunc = unsafe { libc::ftruncate(fd, size as libc::off_t) };
        if trunc < 0 {
            unsafe {
                libc::close(fd);
                libc::shm_unlink(c_name.as_ptr());
            }
            bail!("ftruncate failed: {}", std::io::Error::last_os_error());
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe { libc::close(fd) };
        if ptr == libc::MAP_FAILED {
            unsafe { libc::shm_unlink(c_name.as_ptr()) };
            bail!("mmap failed: {}", std::io::Error::last_os_error());
        }
        unsafe {
            ptr::write_bytes(ptr as *mut u8, 0, std::mem::size_of::<ShmHeader>());
            let hdr = &mut *(ptr as *mut ShmHeader);
            hdr.magic = SHM_MAGIC;
        }
        Ok(Self {
            name: c_name,
            ptr: ptr as *mut u8,
            size,
            owner: true,
            rank: 0,
            world_size,
            last_gen: 0,
        })
    }

    pub fn open(name: &str, rank: usize, world_size: usize) -> Result<Self> {
        let shm_name = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{name}")
        };
        let c_name = CString::new(shm_name)?;
        let size = std::mem::size_of::<ShmHeader>() + SHM_CAPACITY_BYTES;

        let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0o600) };
        if fd < 0 {
            bail!("shm_open failed: {}", std::io::Error::last_os_error());
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe { libc::close(fd) };
        if ptr == libc::MAP_FAILED {
            bail!("mmap failed: {}", std::io::Error::last_os_error());
        }
        let magic = unsafe { (*(ptr as *const ShmHeader)).magic };
        if magic != SHM_MAGIC {
            unsafe { libc::munmap(ptr, size) };
            bail!("Invalid SHM magic");
        }
        Ok(Self {
            name: c_name,
            ptr: ptr as *mut u8,
            size,
            owner: false,
            rank,
            world_size,
            last_gen: 0,
        })
    }

    fn header(&self) -> &ShmHeader {
        unsafe { &*(self.ptr as *const ShmHeader) }
    }

    fn header_mut(&mut self) -> &mut ShmHeader {
        unsafe { &mut *(self.ptr as *mut ShmHeader) }
    }

    fn payload_slice(&self) -> &[u8] {
        let off = std::mem::size_of::<ShmHeader>();
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), SHM_CAPACITY_BYTES) }
    }

    fn payload_slice_mut(&mut self) -> &mut [u8] {
        let off = std::mem::size_of::<ShmHeader>();
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), SHM_CAPACITY_BYTES) }
    }

    /// Rank 0 broadcasts a command to all workers (1..world_size).
    pub fn broadcast(&mut self, payload: &TpBatchPayload) -> Result<()> {
        assert_eq!(self.rank, 0);
        // Wait until all workers finished previous generation before overwriting payload.
        if self.last_gen > 0 {
            for r in 1..self.world_size {
                while self.header().worker_done[r].load(Ordering::Acquire) < self.last_gen {
                    std::hint::spin_loop();
                }
            }
        }
        let written = payload
            .encode_into(self.payload_slice_mut())
            .context("encode TP payload")?;
        let next_gen = self.last_gen + 1;
        let hdr = self.header_mut();
        hdr.cmd_kind = payload.kind as u32;
        hdr.num_seqs = payload.num_seqs;
        hdr.num_tokens = payload.num_tokens;
        hdr.max_seqlen_q = payload.max_seqlen_q;
        hdr.max_seqlen_k = payload.max_seqlen_k;
        hdr.max_blocks_per_seq = payload.max_blocks_per_seq;
        hdr.payload_bytes = written as u32;
        hdr.generation.store(next_gen, Ordering::Release);
        self.last_gen = next_gen;
        Ok(())
    }

    /// Worker rank (> 0) waits for the next generation and decodes the batch payload.
    pub fn recv(&mut self) -> Result<TpBatchPayload> {
        assert!(self.rank > 0);
        let target = self.last_gen + 1;
        let mut spins = 0u32;
        while self.header().generation.load(Ordering::Acquire) < target {
            spins += 1;
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        let hdr = self.header();
        let len = hdr.payload_bytes as usize;
        let payload = TpBatchPayload::decode_from(hdr, &self.payload_slice()[..len])?;
        self.last_gen = target;
        Ok(payload)
    }

    /// Worker acknowledges it has finished reading the payload for the current generation.
    pub fn ack(&self) {
        assert!(self.rank > 0);
        self.header().worker_done[self.rank].store(self.last_gen, Ordering::Release);
    }
}

impl Drop for ShmChannel {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.size);
            if self.owner {
                libc::shm_unlink(self.name.as_ptr());
            }
        }
    }
}
