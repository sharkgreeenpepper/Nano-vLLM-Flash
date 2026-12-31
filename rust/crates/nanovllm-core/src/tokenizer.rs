use anyhow::{Context, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub trait TokenizerBackend: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String>;
    fn eos_token_id(&self) -> Option<i64>;
}

pub struct HfTokenizer {
    inner: Tokenizer,
    eos_id: Option<i64>,
}

impl HfTokenizer {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed to load {}: {e}", tok_path.display()))?;
        let mut eos_id = None;
        let cfg_path = model_dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(tok_str) = val.get("eos_token").and_then(|v| {
                        v.as_str()
                            .or_else(|| v.get("content").and_then(|c| c.as_str()))
                    }) {
                        eos_id = inner.token_to_id(tok_str).map(i64::from);
                    }
                }
            }
        }
        Ok(Self { inner, eos_id })
    }

    pub fn from_tokenizer(inner: Tokenizer, eos_id: Option<i64>) -> Self {
        Self { inner, eos_id }
    }
}

impl TokenizerBackend for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("Tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(token_ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("Tokenizer decode failed: {e}"))
            .context("decode")
    }

    fn eos_token_id(&self) -> Option<i64> {
        self.eos_id
    }
}

/// Incremental UTF-8 safe streaming text accumulator (O(1) sliding window per token).
#[derive(Debug, Default)]
pub struct TextAccumulator {
    pub token_ids: Vec<u32>,
    pub text: String,
    prefix_offset: usize,
    read_offset: usize,
    finalized: bool,
}

impl TextAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, token_id: u32) {
        self.token_ids.push(token_id);
    }

    pub fn flush(&mut self, tokenizer: &dyn TokenizerBackend, final_flush: bool) -> Result<String> {
        let mut delta = String::new();

        if self.read_offset < self.token_ids.len() {
            let prefix_text = if self.prefix_offset < self.read_offset {
                tokenizer.decode(&self.token_ids[self.prefix_offset..self.read_offset], true)?
            } else {
                String::new()
            };
            let new_text = tokenizer.decode(&self.token_ids[self.prefix_offset..], true)?;

            if !new_text.ends_with('\u{FFFD}') {
                if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
                    let piece = &new_text[prefix_text.len()..];
                    delta.push_str(piece);
                    self.text.push_str(piece);
                    self.prefix_offset = self.read_offset;
                    self.read_offset = self.token_ids.len();
                } else if new_text == prefix_text {
                    // E.g. skipped special token (EOS) produced no text.
                    self.read_offset = self.token_ids.len();
                }
            }
        }

        if final_flush && !self.finalized {
            if self.read_offset < self.token_ids.len() {
                let prefix_text = if self.prefix_offset < self.read_offset {
                    tokenizer.decode(&self.token_ids[self.prefix_offset..self.read_offset], true)?
                } else {
                    String::new()
                };
                let final_tail = tokenizer.decode(&self.token_ids[self.prefix_offset..], true)?;
                if final_tail.starts_with(&prefix_text) {
                    let piece = &final_tail[prefix_text.len()..];
                    delta.push_str(piece);
                    self.text.push_str(piece);
                } else {
                    // Fallback: decode full sequence and emit suffix.
                    let full = tokenizer.decode(&self.token_ids, true)?;
                    if full.starts_with(&self.text) {
                        let piece = &full[self.text.len()..];
                        delta.push_str(piece);
                        self.text.push_str(piece);
                    }
                }
                self.read_offset = self.token_ids.len();
            }
            self.finalized = true;
        }

        Ok(delta)
    }
}
