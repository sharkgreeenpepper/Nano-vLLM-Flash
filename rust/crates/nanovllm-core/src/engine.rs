use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::config::Config;
use crate::sampling_params::SamplingParams;
use crate::scheduler::{Clock, MonotonicClock, Scheduler};
use crate::sequence::Sequence;
use crate::tokenizer::TokenizerBackend;

pub trait ModelRunner: Send {
    fn run(&mut self, seqs: &[&Sequence], is_prefill: bool) -> Result<Vec<u32>>;
    fn exit(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenEvent {
    pub seq_id: u64,
    pub token_id: u32,
    pub index: usize,
    pub produced_at: f64,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StepTimings {
    pub scheduler_s: f64,
    pub model_runner_s: f64,
    pub postprocess_s: f64,
}

#[derive(Debug, Clone)]
pub struct StepResult {
    pub outputs: Vec<(u64, Vec<u32>)>,
    pub num_tokens: isize,
    pub tokens: Vec<TokenEvent>,
    pub scheduled: Vec<u64>,
    pub scheduled_at: f64,
    pub timings: StepTimings,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerationOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
}

pub struct LLMEngine<R: ModelRunner> {
    pub config: Config,
    pub scheduler: Scheduler,
    pub model_runner: R,
    pub tokenizer: Arc<dyn TokenizerBackend>,
    clock: Arc<dyn Clock>,
    closed: bool,
}

impl<R: ModelRunner> LLMEngine<R> {
    pub fn new(
        config: Config,
        model_runner: R,
        tokenizer: Arc<dyn TokenizerBackend>,
    ) -> Self {
        let clock: Arc<dyn Clock> = Arc::new(MonotonicClock::new());
        Self::with_clock(config, model_runner, tokenizer, clock)
    }

    pub fn with_clock(
        mut config: Config,
        model_runner: R,
        tokenizer: Arc<dyn TokenizerBackend>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        if config.eos < 0 {
            if let Some(eos) = tokenizer.eos_token_id() {
                config.eos = eos;
            } else if let Some(ref hf_eos) = config.hf_config.eos_token_id {
                config.eos = hf_eos.primary();
            }
        }
        let scheduler = Scheduler::with_clock(&config, Arc::clone(&clock));
        Self {
            config,
            scheduler,
            model_runner,
            tokenizer,
            clock,
            closed: false,
        }
    }

    pub fn now(&self) -> f64 {
        self.clock.now()
    }

    pub fn set_clock(&mut self, clock: Arc<dyn Clock>) {
        self.scheduler.set_clock(Arc::clone(&clock));
        self.clock = clock;
    }

    pub fn exit(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.model_runner.exit()
    }

    pub fn add_request(
        &mut self,
        prompt: PromptInput,
        sampling_params: SamplingParams,
    ) -> Result<u64> {
        sampling_params.validate()?;
        let token_ids = match prompt {
            PromptInput::Text(s) => self.tokenizer.encode(&s)?,
            PromptInput::Tokens(ids) => ids,
        };
        let vocab_size = self.config.hf_config.vocab_size;
        if token_ids.is_empty() || token_ids.iter().any(|&t| (t as usize) >= vocab_size) {
            bail!("Prompt must contain valid, nonempty token IDs");
        }
        let total_tokens = token_ids.len().checked_add(sampling_params.max_tokens);
        if total_tokens.is_none_or(|t| t > self.config.max_model_len) {
            bail!("Prompt plus output exceeds max_model_len");
        }
        // The last sampled token does not need a KV slot; all preceding tokens do.
        let kv_cap = (self.config.num_kvcache_blocks.max(0) as usize)
            .saturating_mul(self.config.kvcache_block_size);
        if total_tokens.unwrap().saturating_sub(1) > kv_cap {
            bail!("Prompt plus output cannot fit in the KV pool");
        }
        let seq = Sequence::new(token_ids, sampling_params, self.config.kvcache_block_size);
        self.scheduler.add(seq)
    }

    pub fn cancel_request(&mut self, seq_id: u64) -> bool {
        self.scheduler.cancel(seq_id)
    }

    pub fn is_finished(&self) -> bool {
        self.scheduler.is_finished()
    }

    pub fn step(&mut self) -> Result<(Vec<(u64, Vec<u32>)>, isize)> {
        let res = self.step_with_events()?;
        Ok((res.outputs, res.num_tokens))
    }

    pub fn step_with_events(&mut self) -> Result<StepResult> {
        let t0 = Instant::now();
        let (seq_ids, is_prefill) = self.scheduler.schedule()?;
        let t1 = Instant::now();
        let scheduled_at = self.clock.now();

        let before: Vec<usize> = seq_ids
            .iter()
            .map(|id| self.scheduler.sequences[id].num_completion_tokens())
            .collect();
        let num_tokens: isize = if is_prefill {
            seq_ids
                .iter()
                .map(|id| self.scheduler.sequences[id].num_scheduled_tokens as isize)
                .sum()
        } else {
            -(seq_ids.len() as isize)
        };

        let seq_refs: Vec<&Sequence> = seq_ids
            .iter()
            .map(|id| &self.scheduler.sequences[id])
            .collect();
        let token_ids = self.model_runner.run(&seq_refs, is_prefill)?;
        let t2 = Instant::now();
        let produced_at = self.clock.now();

        self.scheduler.postprocess(&seq_ids, &token_ids, is_prefill)?;
        let t3 = Instant::now();

        let mut outputs = Vec::new();
        let mut events = Vec::new();
        for (&seq_id, &prev_comp) in seq_ids.iter().zip(before.iter()) {
            let seq = &self.scheduler.sequences[&seq_id];
            if seq.is_finished() {
                outputs.push((seq_id, seq.completion_token_ids().to_vec()));
            }
            if seq.num_completion_tokens() == prev_comp {
                continue;
            }
            let finish_reason = if seq.is_finished() {
                let is_eos = !seq.ignore_eos
                    && self.config.eos >= 0
                    && seq.last_token as i64 == self.config.eos;
                Some(if is_eos { "stop" } else { "length" }.to_string())
            } else {
                None
            };
            events.push(TokenEvent {
                seq_id,
                token_id: seq.last_token,
                index: seq.num_completion_tokens() - 1,
                produced_at,
                finish_reason,
            });
        }

        // Reclaim finished sequence storage after extracting outputs/events.
        for &(seq_id, _) in &outputs {
            self.scheduler.sequences.remove(&seq_id);
        }

        Ok(StepResult {
            outputs,
            num_tokens,
            tokens: events,
            scheduled: seq_ids,
            scheduled_at,
            timings: StepTimings {
                scheduler_s: (t1 - t0).as_secs_f64(),
                model_runner_s: (t2 - t1).as_secs_f64(),
                postprocess_s: (t3 - t2).as_secs_f64(),
            },
        })
    }

    pub fn generate(
        &mut self,
        prompts: Vec<PromptInput>,
        sampling_params: Vec<SamplingParams>,
    ) -> Result<Vec<GenerationOutput>> {
        if prompts.len() != sampling_params.len() {
            bail!("Each prompt needs one SamplingParams");
        }
        let mut seq_ids = Vec::with_capacity(prompts.len());
        for (prompt, sp) in prompts.into_iter().zip(sampling_params.into_iter()) {
            seq_ids.push(self.add_request(prompt, sp)?);
        }
        let mut finished: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        while !self.is_finished() {
            let (outputs, _) = self.step()?;
            for (seq_id, tokens) in outputs {
                finished.insert(seq_id, tokens);
            }
        }
        let mut results = Vec::with_capacity(seq_ids.len());
        for seq_id in seq_ids {
            let token_ids = finished.remove(&seq_id).unwrap_or_default();
            let text = self.tokenizer.decode(&token_ids, true)?;
            results.push(GenerationOutput { text, token_ids });
        }
        Ok(results)
    }
}

impl<R: ModelRunner> Drop for LLMEngine<R> {
    fn drop(&mut self) {
        let _ = self.exit();
    }
}
