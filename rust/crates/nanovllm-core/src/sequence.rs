use std::sync::atomic::{AtomicU64, Ordering};

use crate::sampling_params::SamplingParams;

static NEXT_SEQ_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    Running,
    Finished,
}

#[derive(Debug, Clone)]
pub struct Sequence {
    pub seq_id: u64,
    pub status: SequenceStatus,
    pub token_ids: Vec<u32>,
    pub last_token: u32,
    pub num_prompt_tokens: usize,
    pub num_cached_tokens: usize,
    pub num_scheduled_tokens: usize,
    pub is_prefill: bool,
    pub block_table: Vec<usize>,
    pub block_size: usize,
    pub temperature: f32,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    pub prefill_queued_at: f64,
    pub computed_high_watermark: usize,
}

impl Sequence {
    pub fn new(token_ids: Vec<u32>, sampling_params: SamplingParams, block_size: usize) -> Self {
        assert!(!token_ids.is_empty(), "Sequence requires at least one token");
        assert!(block_size > 0, "block_size must be positive");
        let last_token = *token_ids.last().unwrap();
        let num_prompt_tokens = token_ids.len();
        Self {
            seq_id: NEXT_SEQ_ID.fetch_add(1, Ordering::Relaxed),
            status: SequenceStatus::Waiting,
            token_ids,
            last_token,
            num_prompt_tokens,
            num_cached_tokens: 0,
            num_scheduled_tokens: 0,
            is_prefill: true,
            block_table: Vec::new(),
            block_size,
            temperature: sampling_params.temperature,
            max_tokens: sampling_params.max_tokens,
            ignore_eos: sampling_params.ignore_eos,
            prefill_queued_at: 0.0,
            computed_high_watermark: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.token_ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.token_ids.len()
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.status == SequenceStatus::Finished
    }

    #[inline]
    pub fn num_completion_tokens(&self) -> usize {
        self.token_ids.len() - self.num_prompt_tokens
    }

    #[inline]
    pub fn prompt_token_ids(&self) -> &[u32] {
        &self.token_ids[..self.num_prompt_tokens]
    }

    #[inline]
    pub fn completion_token_ids(&self) -> &[u32] {
        &self.token_ids[self.num_prompt_tokens..]
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.token_ids.len().div_ceil(self.block_size)
    }

    #[inline]
    pub fn last_block_num_tokens(&self) -> usize {
        self.token_ids.len() - (self.num_blocks() - 1) * self.block_size
    }

    #[inline]
    pub fn block(&self, i: usize) -> &[u32] {
        assert!(i < self.num_blocks());
        let start = i * self.block_size;
        let end = ((i + 1) * self.block_size).min(self.token_ids.len());
        &self.token_ids[start..end]
    }

    #[inline]
    pub fn append_token(&mut self, token_id: u32) {
        self.token_ids.push(token_id);
        self.last_token = token_id;
    }
}
