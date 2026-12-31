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

/// Incremental UTF-8 safe streaming text accumulator (bounded O(1) sliding window per token).
///
/// Mirrors `tokenizers::DecodeStream`'s prefix-window algorithm while also:
/// - discarding zero-output tokens (e.g. skipped special tokens when `ignore_eos = true`)
///   from the active decode window so consecutive special tokens stay O(1),
/// - gracefully handling decoder boundary rewrites without O(N^2) stalls or tail loss.
#[derive(Debug, Default)]
pub struct TextAccumulator {
    pub token_ids: Vec<u32>,
    pub text: String,
    window: Vec<u32>,
    prefix_len: usize,
    prefix_text: String,
    finalized: bool,
}

fn common_char_prefix_len(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.char_indices())
        .take_while(|((_, ca), (_, cb))| ca == cb)
        .last()
        .map(|((idx, ch), _)| idx + ch.len_utf8())
        .unwrap_or(0)
}

impl TextAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, token_id: u32) {
        self.token_ids.push(token_id);
        self.window.push(token_id);
    }

    pub fn flush(&mut self, tokenizer: &dyn TokenizerBackend, final_flush: bool) -> Result<String> {
        let mut delta = String::new();

        if self.window.len() > self.prefix_len {
            let new_text = tokenizer.decode(&self.window, true)?;
            if !new_text.ends_with('\u{FFFD}') {
                if new_text.len() > self.prefix_text.len()
                    && new_text.starts_with(&self.prefix_text)
                {
                    let piece = &new_text[self.prefix_text.len()..];
                    delta.push_str(piece);
                    self.text.push_str(piece);
                    self.window.drain(..self.prefix_len);
                    self.prefix_len = self.window.len();
                    self.prefix_text = tokenizer.decode(&self.window, true)?;
                } else if new_text == self.prefix_text {
                    // Skipped special token(s) produced no text: drop them from the sliding
                    // window while keeping the prefix context intact so decode stays O(1).
                    self.window.truncate(self.prefix_len);
                } else {
                    // Decoder rewrote a boundary character: emit suffix past the common prefix
                    // and advance the window to avoid stalling into O(N^2) re-decoding.
                    let common = common_char_prefix_len(&self.prefix_text, &new_text);
                    let piece = &new_text[common..];
                    delta.push_str(piece);
                    self.text.push_str(piece);
                    self.window.drain(..self.prefix_len);
                    self.prefix_len = self.window.len();
                    self.prefix_text = tokenizer.decode(&self.window, true)?;
                }
            } else if self.window.len().saturating_sub(self.prefix_len) >= 32 {
                // Guard against unbounded growth on pathological invalid UTF-8 runs.
                let common = common_char_prefix_len(&self.prefix_text, &new_text);
                let piece = &new_text[common..];
                delta.push_str(piece);
                self.text.push_str(piece);
                self.window.drain(..self.prefix_len);
                self.prefix_len = self.window.len();
                self.prefix_text = tokenizer.decode(&self.window, true)?;
            }
        }

        if final_flush && !self.finalized {
            if self.window.len() > self.prefix_len {
                let final_tail = tokenizer.decode(&self.window, true)?;
                if final_tail.starts_with(&self.prefix_text) {
                    let piece = &final_tail[self.prefix_text.len()..];
                    delta.push_str(piece);
                    self.text.push_str(piece);
                } else {
                    let full = tokenizer.decode(&self.token_ids, true)?;
                    if full.starts_with(&self.text) {
                        let piece = &full[self.text.len()..];
                        delta.push_str(piece);
                        self.text.push_str(piece);
                    } else {
                        // Last-resort: decode only the uncommitted tail tokens so text is never dropped.
                        let tail_only = tokenizer.decode(&self.window[self.prefix_len..], true)?;
                        delta.push_str(&tail_only);
                        self.text.push_str(&tail_only);
                    }
                }
                self.window.drain(..self.prefix_len);
                self.prefix_len = self.window.len();
                self.prefix_text = tokenizer.decode(&self.window, true)?;
            }
            self.finalized = true;
        }

        Ok(delta)
    }
}
