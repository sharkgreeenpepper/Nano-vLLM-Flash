use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub max_tokens: usize,
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            max_tokens: 64,
            ignore_eos: false,
        }
    }
}

impl SamplingParams {
    pub fn new(temperature: f32, max_tokens: usize, ignore_eos: bool) -> Result<Self> {
        let params = Self {
            temperature,
            max_tokens,
            ignore_eos,
        };
        params.validate()?;
        Ok(params)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            bail!("temperature must be finite and nonnegative (0 selects greedy)");
        }
        if self.max_tokens < 1 {
            bail!("max_tokens must be positive");
        }
        Ok(())
    }
}
