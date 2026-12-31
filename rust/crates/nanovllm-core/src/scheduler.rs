use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::block_manager::BlockManager;
use crate::config::{Config, KvAllocation, SchedulerPolicy};
use crate::sequence::{Sequence, SequenceStatus};

pub trait Clock: Send + Sync {
    fn now(&self) -> f64;
}

pub struct MonotonicClock {
    origin: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Clock for MonotonicClock {
    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
}

#[derive(Clone, Default)]
pub struct ManualClock {
    now: Arc<Mutex<f64>>,
}

impl ManualClock {
    pub fn new(initial: f64) -> Self {
        Self {
            now: Arc::new(Mutex::new(initial)),
        }
    }

    pub fn advance(&self, delta: f64) {
        *self.now.lock().unwrap() += delta;
    }

    pub fn set(&self, val: f64) {
        *self.now.lock().unwrap() = val;
    }
}

impl Clock for ManualClock {
    fn now(&self) -> f64 {
        *self.now.lock().unwrap()
    }
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct SchedulerStats {
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub phase_switches: u64,
    pub prefill_streak_guards: u64,
    pub prefill_wait_guards: u64,
    pub kv_capacity_blocks: u64,
    pub kv_admission_blocks: u64,
    pub prefix_cached_tokens: u64,
    pub prefix_lookup_tokens: u64,
    pub preemptions: u64,
    pub partial_prefill_preemptions: u64,
    pub recomputed_prefill_tokens: u64,
    pub cancellations: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerSnapshot {
    #[serde(flatten)]
    pub stats: SchedulerStats,
    pub policy: String,
    pub phase: String,
    pub decode_streak: usize,
    pub waiting: usize,
    pub running: usize,
    pub selected_budget: usize,
    pub decode_gap_ewma_s: f64,
    pub prefill_token_ewma_s: f64,
    pub oldest_prefill_wait_s: f64,
    pub kv_used_blocks: usize,
    pub kv_total_blocks: usize,
}

pub struct Scheduler {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub eos: i64,
    pub block_size: usize,
    pub block_manager: BlockManager,
    pub incremental_kv: bool,
    pub kv_admission: bool,
    pub waiting: VecDeque<u64>,
    pub running: VecDeque<u64>,
    pub sequences: HashMap<u64, Sequence>,
    pub policy: SchedulerPolicy,
    pub max_consecutive_decodes: usize,
    pub decode_prefill_token_budget: usize,
    pub target_tpot_s: f64,
    pub prefill_max_wait_s: f64,
    pub chunk_sizes: Vec<usize>,
    clock: Arc<dyn Clock>,

    pub decode_streak: usize,
    pub stats: SchedulerStats,
    pub phase: &'static str,
    pub decode_gap_s: f64,
    pub decode_step_s: f64,
    pub decode_batch_size: usize,
    pub prefill_token_s: f64,
    pub chunk_index: usize,
    pub last_token_at: HashMap<u64, f64>,
    pub first_token_at: HashMap<u64, f64>,
    pub selected_budget: usize,
    pub step_started_at: f64,
}

impl Scheduler {
    pub fn new(config: &Config) -> Self {
        Self::with_clock(config, Arc::new(MonotonicClock::new()))
    }

    pub fn with_clock(config: &Config, clock: Arc<dyn Clock>) -> Self {
        assert!(
            config.num_kvcache_blocks > 0,
            "num_kvcache_blocks must be resolved before constructing Scheduler"
        );
        let chunk_set: BTreeSet<usize> = config
            .adaptive_chunk_sizes
            .iter()
            .map(|&n| n.min(config.max_num_batched_tokens))
            .collect();
        let chunk_sizes: Vec<usize> = chunk_set.into_iter().collect();
        let mut s = Self {
            max_num_seqs: config.max_num_seqs,
            max_num_batched_tokens: config.max_num_batched_tokens,
            eos: config.eos,
            block_size: config.kvcache_block_size,
            block_manager: BlockManager::new(
                config.num_kvcache_blocks as usize,
                config.kvcache_block_size,
            ),
            incremental_kv: config.kv_allocation == KvAllocation::Incremental,
            kv_admission: config.kv_admission,
            waiting: VecDeque::new(),
            running: VecDeque::new(),
            sequences: HashMap::new(),
            policy: config.scheduler_policy,
            max_consecutive_decodes: config.max_consecutive_decodes,
            decode_prefill_token_budget: config.decode_prefill_token_budget,
            target_tpot_s: config.target_tpot_s,
            prefill_max_wait_s: config.prefill_max_wait_s,
            chunk_sizes,
            clock,
            decode_streak: 0,
            stats: SchedulerStats::default(),
            phase: "idle",
            decode_gap_s: 0.0,
            decode_step_s: 0.0,
            decode_batch_size: 1,
            prefill_token_s: 0.0,
            chunk_index: 0,
            last_token_at: HashMap::new(),
            first_token_at: HashMap::new(),
            selected_budget: config.max_num_batched_tokens,
            step_started_at: 0.0,
        };
        s.reset_stats();
        s
    }

    pub fn set_clock(&mut self, clock: Arc<dyn Clock>) {
        self.clock = clock;
    }

    pub fn reset_stats(&mut self) {
        self.decode_streak = 0;
        self.stats = SchedulerStats::default();
        self.phase = "idle";
        self.decode_gap_s = 0.0;
        self.decode_step_s = 0.0;
        self.decode_batch_size = 1;
        self.prefill_token_s = 0.0;
        self.chunk_index = 0;
        self.last_token_at.clear();
        self.first_token_at.clear();
        self.selected_budget = self.max_num_batched_tokens;
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let now = self.clock.now();
        let oldest_prefill_wait_s = self
            .waiting
            .iter()
            .map(|id| now - self.sequences[id].prefill_queued_at)
            .fold(0.0_f64, f64::max);
        SchedulerSnapshot {
            stats: self.stats.clone(),
            policy: self.policy.as_str().to_string(),
            phase: self.phase.to_string(),
            decode_streak: self.decode_streak,
            waiting: self.waiting.len(),
            running: self.running.len(),
            selected_budget: self.selected_budget,
            decode_gap_ewma_s: self.decode_gap_s,
            prefill_token_ewma_s: self.prefill_token_s,
            oldest_prefill_wait_s,
            kv_used_blocks: self.block_manager.used_block_ids.len(),
            kv_total_blocks: self.block_manager.blocks.len(),
        }
    }

    pub fn is_finished(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    pub fn seq(&self, seq_id: u64) -> Option<&Sequence> {
        self.sequences.get(&seq_id)
    }

    pub fn seq_mut(&mut self, seq_id: u64) -> Option<&mut Sequence> {
        self.sequences.get_mut(&seq_id)
    }

    pub fn add(&mut self, mut seq: Sequence) -> Result<u64> {
        if seq.num_blocks() > self.block_manager.blocks.len() {
            bail!("Prompt cannot fit in the KV pool");
        }
        seq.prefill_queued_at = self.clock.now();
        let id = seq.seq_id;
        self.sequences.insert(id, seq);
        self.waiting.push_back(id);
        Ok(id)
    }

    pub fn cancel(&mut self, seq_id: u64) -> bool {
        let found_in_waiting = self.waiting.iter().position(|&id| id == seq_id);
        if let Some(pos) = found_in_waiting {
            self.waiting.remove(pos);
        } else if let Some(pos) = self.running.iter().position(|&id| id == seq_id) {
            self.running.remove(pos);
        } else {
            return false;
        }
        if let Some(mut seq) = self.sequences.remove(&seq_id) {
            self.block_manager.deallocate(&mut seq);
            seq.status = SequenceStatus::Finished;
        }
        self.last_token_at.remove(&seq_id);
        self.first_token_at.remove(&seq_id);
        self.stats.cancellations += 1;
        true
    }

    pub fn schedule(&mut self) -> Result<(Vec<u64>, bool)> {
        self.step_started_at = self.clock.now();
        if self.is_finished() {
            bail!("Cannot schedule an empty engine");
        }
        let mut prefer_decode = false;
        if self.policy == SchedulerPolicy::DecodeAware
            && !self.running.is_empty()
            && !self.waiting.is_empty()
        {
            prefer_decode = self.decode_streak < self.max_consecutive_decodes;
            if !prefer_decode {
                self.stats.prefill_streak_guards += 1;
            }
        }
        if self.policy == SchedulerPolicy::Adaptive
            && !self.running.is_empty()
            && !self.waiting.is_empty()
        {
            let head = self.waiting[0];
            let wait = self.step_started_at - self.sequences[&head].prefill_queued_at;
            let mut limit = if self.decode_gap_s >= self.target_tpot_s {
                2
            } else {
                1
            };
            if wait >= self.prefill_max_wait_s {
                limit = 1;
                self.stats.prefill_wait_guards += 1;
            }
            prefer_decode = self.decode_streak < limit;
        }
        if self.policy == SchedulerPolicy::AdaptiveV2
            && !self.running.is_empty()
            && !self.waiting.is_empty()
        {
            let head = self.waiting[0];
            let wait = self.step_started_at - self.sequences[&head].prefill_queued_at;
            let max_chunk = *self.chunk_sizes.last().unwrap() as f64;
            let enough_slack = self.tpot_slack() >= max_chunk * self.prefill_token_s;
            prefer_decode =
                self.decode_streak < 1 || (!enough_slack && wait < self.prefill_max_wait_s);
            if !prefer_decode && wait >= self.prefill_max_wait_s {
                self.stats.prefill_wait_guards += 1;
            }
        }

        if prefer_decode {
            let seqs = self.schedule_decode();
            if !seqs.is_empty() {
                return Ok(self.record_schedule(seqs, false));
            }
        }

        let mut budget = self.max_num_batched_tokens;
        if self.policy == SchedulerPolicy::DecodeAware && !self.running.is_empty() {
            budget = budget.min(self.decode_prefill_token_budget);
        } else if self.policy == SchedulerPolicy::Adaptive {
            budget = self.adaptive_budget();
        } else if self.policy == SchedulerPolicy::AdaptiveV2 {
            budget = self.slack_budget();
        }
        self.selected_budget = budget;
        let seqs = self.schedule_prefill(budget);
        if !seqs.is_empty() {
            return Ok(self.record_schedule(seqs, true));
        }

        let seqs = self.schedule_decode();
        if !seqs.is_empty() {
            return Ok(self.record_schedule(seqs, false));
        }

        // Decode may have evicted its last sequence; re-enter prefill.
        self.selected_budget = self.max_num_batched_tokens;
        let seqs = self.schedule_prefill(self.max_num_batched_tokens);
        if !seqs.is_empty() {
            return Ok(self.record_schedule(seqs, true));
        }
        bail!("No request can make progress with the current KV capacity");
    }

    pub fn adaptive_budget(&self) -> usize {
        if self.running.is_empty() {
            return *self.chunk_sizes.last().unwrap();
        }
        let mut budget = self.chunk_sizes[self.chunk_index];
        if self.prefill_token_s > 0.0 {
            let decode_cost = self.decode_step_s
                * (self.running.len() as f64 / self.decode_batch_size as f64).max(1.0);
            let headroom = (0.9 * self.target_tpot_s - decode_cost).max(0.0);
            let affordable = self
                .chunk_sizes
                .iter()
                .copied()
                .filter(|&n| (n as f64) * self.prefill_token_s <= headroom)
                .next_back()
                .unwrap_or(self.chunk_sizes[0]);
            budget = budget.min(affordable);
        }
        budget
    }

    pub fn tpot_slack(&self) -> f64 {
        let batch_limit = self.max_num_seqs.min(self.max_num_batched_tokens);
        let decode_batches = self.running.len().div_ceil(batch_limit) as f64;
        let decode_cost = self.decode_step_s
            * decode_batches.max(self.running.len() as f64 / self.decode_batch_size as f64);
        let min_allowance = self
            .running
            .iter()
            .map(|id| {
                let s = &self.sequences[id];
                let first = self
                    .first_token_at
                    .get(id)
                    .copied()
                    .unwrap_or(self.step_started_at);
                self.target_tpot_s * (s.num_completion_tokens() as f64)
                    - (self.step_started_at - first)
            })
            .fold(f64::INFINITY, f64::min);
        min_allowance - decode_cost
    }

    pub fn slack_budget(&self) -> usize {
        if self.running.is_empty() || self.prefill_token_s == 0.0 {
            return *self.chunk_sizes.last().unwrap();
        }
        let slack = self.tpot_slack();
        self.chunk_sizes
            .iter()
            .copied()
            .filter(|&n| (n as f64) * self.prefill_token_s <= slack)
            .next_back()
            .unwrap_or(self.chunk_sizes[0])
    }

    fn observe_step(&mut self, seq_ids: &[u64], is_prefill: bool, now: f64) {
        let elapsed = now - self.step_started_at;
        let ewma = |old: f64, value: f64| -> f64 {
            if old != 0.0 {
                0.8 * old + 0.2 * value
            } else {
                value
            }
        };
        if is_prefill {
            let tokens: usize = seq_ids
                .iter()
                .map(|id| self.sequences[id].num_scheduled_tokens)
                .sum();
            if tokens > 0 {
                self.prefill_token_s = ewma(self.prefill_token_s, elapsed / tokens as f64);
            }
        } else {
            let mut max_gap: Option<f64> = None;
            for id in seq_ids {
                if let Some(&last) = self.last_token_at.get(id) {
                    let gap = now - last;
                    max_gap = Some(max_gap.map_or(gap, |m| m.max(gap)));
                }
            }
            if let Some(g) = max_gap {
                self.decode_gap_s = ewma(self.decode_gap_s, g);
                if self.policy == SchedulerPolicy::Adaptive {
                    if self.decode_gap_s >= 0.9 * self.target_tpot_s {
                        self.chunk_index = self.chunk_index.saturating_sub(1);
                    } else if self.decode_gap_s < 0.7 * self.target_tpot_s {
                        self.chunk_index = (self.chunk_index + 1).min(self.chunk_sizes.len() - 1);
                    }
                }
            }
            self.decode_step_s = ewma(self.decode_step_s, elapsed);
            self.decode_batch_size = seq_ids.len().max(1);
        }
    }

    fn record_schedule(&mut self, seq_ids: Vec<u64>, is_prefill: bool) -> (Vec<u64>, bool) {
        let phase = if is_prefill { "prefill" } else { "decode" };
        if self.phase != phase && self.phase != "idle" {
            self.stats.phase_switches += 1;
        }
        self.phase = phase;
        let tokens: u64 = seq_ids
            .iter()
            .map(|id| self.sequences[id].num_scheduled_tokens as u64)
            .sum();
        if is_prefill {
            self.stats.prefill_steps += 1;
            self.stats.prefill_tokens += tokens;
            self.decode_streak = 0;
        } else {
            self.stats.decode_steps += 1;
            self.stats.decode_tokens += tokens;
            self.decode_streak += 1;
        }
        (seq_ids, is_prefill)
    }

    fn decode_growth(&self, seq_id: u64) -> usize {
        let seq = &self.sequences[&seq_id];
        let steps = self
            .block_size
            .min(seq.max_tokens.saturating_sub(seq.num_completion_tokens()));
        let end = seq.len() + steps - 1;
        end.div_ceil(self.block_size)
            .saturating_sub(seq.block_table.len())
    }

    fn schedule_prefill(&mut self, budget: usize) -> Vec<u64> {
        let mut scheduled = Vec::new();
        let mut num_batched_tokens = 0usize;

        while !self.waiting.is_empty() && scheduled.len() < self.max_num_seqs {
            let seq_id = self.waiting[0];
            let remaining = budget - num_batched_tokens;
            if remaining == 0 {
                break;
            }
            let (new_allocation, num_cached_blocks, needed, num_tokens, seq_len, seq_num_blocks, seq_max_tokens, seq_num_comp) = {
                let seq = &self.sequences[&seq_id];
                let new_alloc = seq.block_table.is_empty();
                let (cached_blocks, need, tokens) = if new_alloc {
                    let (cb, nd) = self.block_manager.allocation_requirement(
                        seq,
                        if self.incremental_kv {
                            Some(remaining)
                        } else {
                            None
                        },
                    );
                    (cb, nd, seq.num_tokens() - cb * self.block_size)
                } else {
                    let tokens = seq.num_tokens() - seq.num_cached_tokens;
                    let nd = self
                        .block_manager
                        .blocks_needed(seq, tokens.min(remaining));
                    (0, nd, tokens)
                };
                (
                    new_alloc,
                    cached_blocks,
                    need,
                    tokens,
                    seq.len(),
                    seq.num_blocks(),
                    seq.max_tokens,
                    seq.num_completion_tokens(),
                )
            };

            // Only allow chunked prefill for the first sequence in the batch.
            if remaining < num_tokens && !scheduled.is_empty() {
                break;
            }
            let scheduled_tokens = num_tokens.min(remaining);
            let free = self.block_manager.free_block_ids.len();
            if free < needed {
                self.stats.kv_capacity_blocks += 1;
                break;
            }
            if self.kv_admission {
                let mut reserve: usize = self
                    .running
                    .iter()
                    .map(|&id| self.decode_growth(id))
                    .sum();
                if scheduled_tokens == num_tokens {
                    let remaining_output = seq_max_tokens.saturating_sub(seq_num_comp + 1);
                    let end = seq_len + self.block_size.min(remaining_output);
                    reserve += end.div_ceil(self.block_size).saturating_sub(seq_num_blocks);
                }
                if free - needed < reserve {
                    self.stats.kv_admission_blocks += 1;
                    break;
                }
            }

            let seq = self.sequences.get_mut(&seq_id).unwrap();
            if new_allocation {
                self.block_manager.allocate(
                    seq,
                    num_cached_blocks,
                    if self.incremental_kv {
                        Some(scheduled_tokens)
                    } else {
                        None
                    },
                );
                self.stats.prefix_cached_tokens += seq.num_cached_tokens as u64;
                self.stats.prefix_lookup_tokens +=
                    (seq.num_blocks().saturating_sub(1) * self.block_size) as u64;
            } else if self.incremental_kv {
                self.block_manager.reserve(seq, scheduled_tokens);
            }
            seq.num_scheduled_tokens = scheduled_tokens;
            num_batched_tokens += scheduled_tokens;
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens() {
                seq.status = SequenceStatus::Running;
                self.waiting.pop_front();
                self.running.push_back(seq_id);
            }
            scheduled.push(seq_id);
        }

        scheduled
    }

    fn schedule_decode(&mut self) -> Vec<u64> {
        let mut scheduled = Vec::new();
        let limit = self.max_num_seqs.min(self.max_num_batched_tokens);

        while !self.running.is_empty() && scheduled.len() < limit {
            let seq_id = self.running.pop_front().unwrap();
            let mut preempted_self = false;
            while !self.block_manager.can_append(&self.sequences[&seq_id]) {
                // Reclaim resident partial prefills first so they cannot strand the only decoder.
                let partial = self
                    .waiting
                    .iter()
                    .rev()
                    .copied()
                    .find(|id| !self.sequences[id].block_table.is_empty());
                if let Some(pid) = partial {
                    self.preempt(pid);
                } else if let Some(victim) = self.running.pop_back() {
                    self.preempt(victim);
                } else {
                    self.preempt(seq_id);
                    preempted_self = true;
                    break;
                }
            }
            if !preempted_self {
                let seq = self.sequences.get_mut(&seq_id).unwrap();
                seq.num_scheduled_tokens = 1;
                seq.is_prefill = false;
                self.block_manager.may_append(seq);
                scheduled.push(seq_id);
            }
        }

        if self.policy == SchedulerPolicy::PrefillFirst {
            for &id in scheduled.iter().rev() {
                self.running.push_front(id);
            }
        } else {
            for &id in &scheduled {
                self.running.push_back(id);
            }
        }

        scheduled
    }

    pub fn preempt(&mut self, seq_id: u64) {
        self.stats.preemptions += 1;
        let is_waiting = self.sequences[&seq_id].status == SequenceStatus::Waiting;
        if is_waiting {
            self.stats.partial_prefill_preemptions += 1;
            if let Some(pos) = self.waiting.iter().position(|&id| id == seq_id) {
                self.waiting.remove(pos);
            }
        }
        let now = self.clock.now();
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.status = SequenceStatus::Waiting;
        seq.is_prefill = true;
        seq.prefill_queued_at = now;
        self.block_manager.deallocate(seq);
        self.waiting.push_front(seq_id);
    }

    pub fn postprocess(
        &mut self,
        seq_ids: &[u64],
        token_ids: &[u32],
        is_prefill: bool,
    ) -> Result<()> {
        if seq_ids.len() != token_ids.len() {
            bail!("Model returned a different number of samples than scheduled requests");
        }
        let now = self.clock.now();
        if matches!(
            self.policy,
            SchedulerPolicy::Adaptive | SchedulerPolicy::AdaptiveV2
        ) {
            self.observe_step(seq_ids, is_prefill, now);
        }
        for (&seq_id, &token_id) in seq_ids.iter().zip(token_ids.iter()) {
            let mut finished = false;
            {
                let seq = self.sequences.get_mut(&seq_id).unwrap();
                let end = seq.num_cached_tokens + seq.num_scheduled_tokens;
                if is_prefill {
                    let recomputed = end
                        .min(seq.computed_high_watermark)
                        .saturating_sub(seq.num_cached_tokens);
                    self.stats.recomputed_prefill_tokens += recomputed as u64;
                }
                seq.computed_high_watermark = seq.computed_high_watermark.max(end);
                self.block_manager.hash_blocks(seq);
                seq.num_cached_tokens += seq.num_scheduled_tokens;
                seq.num_scheduled_tokens = 0;
                if is_prefill && seq.num_cached_tokens < seq.num_tokens() {
                    seq.prefill_queued_at = self.clock.now();
                    continue;
                }
                seq.append_token(token_id);
                if matches!(
                    self.policy,
                    SchedulerPolicy::Adaptive | SchedulerPolicy::AdaptiveV2
                ) {
                    self.last_token_at.insert(seq_id, now);
                    if self.policy == SchedulerPolicy::AdaptiveV2 {
                        self.first_token_at.entry(seq_id).or_insert(now);
                    }
                }
                let hit_eos = !seq.ignore_eos && self.eos >= 0 && token_id as i64 == self.eos;
                if hit_eos || seq.num_completion_tokens() == seq.max_tokens {
                    seq.status = SequenceStatus::Finished;
                    self.block_manager.deallocate(seq);
                    finished = true;
                }
            }
            if finished {
                if let Some(pos) = self.running.iter().position(|&id| id == seq_id) {
                    self.running.remove(pos);
                }
                self.last_token_at.remove(&seq_id);
                self.first_token_at.remove(&seq_id);
            }
        }
        Ok(())
    }
}
