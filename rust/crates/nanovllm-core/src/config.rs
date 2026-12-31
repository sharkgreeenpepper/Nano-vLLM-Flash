use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvAllocation {
    Full,
    Incremental,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerPolicy {
    PrefillFirst,
    DecodeAware,
    Adaptive,
    AdaptiveV2,
}

impl SchedulerPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PrefillFirst => "prefill_first",
            Self::DecodeAware => "decode_aware",
            Self::Adaptive => "adaptive",
            Self::AdaptiveV2 => "adaptive_v2",
        }
    }

    pub fn from_cli(s: &str) -> Result<Self> {
        match s {
            "original" | "prefill_first" => Ok(Self::PrefillFirst),
            "decode_aware" => Ok(Self::DecodeAware),
            "adaptive" => Ok(Self::Adaptive),
            "adaptive_v2" => Ok(Self::AdaptiveV2),
            other => bail!(
                "scheduler_policy must be prefill_first, decode_aware, adaptive or adaptive_v2 (got {other})"
            ),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i64),
    Multiple(Vec<i64>),
}

impl EosTokenId {
    pub fn primary(&self) -> i64 {
        match self {
            Self::Single(id) => *id,
            Self::Multiple(ids) => ids.first().copied().unwrap_or(-1),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct HfConfig {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub dual_chunk_attention_config: Option<serde_json::Value>,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_rope_theta() -> f64 {
    1_000_000.0
}

impl HfConfig {
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        Ok(cfg)
    }

    pub fn resolved_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn qkv_bias(&self) -> bool {
        if self.model_type == "qwen2" {
            true
        } else {
            self.attention_bias.unwrap_or(false)
        }
    }

    pub fn qk_norm(&self) -> bool {
        self.model_type == "qwen3"
    }

    pub fn effective_rope_config(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        fn non_empty(v: &serde_json::Value) -> Option<&serde_json::Map<String, serde_json::Value>> {
            v.as_object().filter(|m| !m.is_empty())
        }
        self.rope_parameters
            .as_ref()
            .and_then(non_empty)
            .or_else(|| self.rope_scaling.as_ref().and_then(non_empty))
    }

    pub fn resolved_rope_theta(&self) -> f64 {
        if let Some(obj) = self.effective_rope_config() {
            if let Some(theta) = obj.get("rope_theta").and_then(|v| v.as_f64()) {
                return theta;
            }
        }
        self.rope_theta
    }

    pub fn dtype_str(&self) -> &str {
        self.dtype
            .as_deref()
            .or(self.torch_dtype.as_deref())
            .unwrap_or("bfloat16")
    }

    pub fn dtype_itemsize(&self) -> usize {
        match self.dtype_str() {
            "bfloat16" | "float16" => 2,
            "float32" => 4,
            _ => 2,
        }
    }

    pub fn dummy(vocab_size: usize) -> Self {
        Self {
            model_type: "qwen3".to_string(),
            architectures: vec!["Qwen3ForCausalLM".to_string()],
            vocab_size,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 2,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: Some(128),
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            hidden_act: "silu".to_string(),
            rope_theta: 1_000_000.0,
            rope_scaling: None,
            rope_parameters: None,
            tie_word_embeddings: true,
            attention_bias: Some(false),
            eos_token_id: Some(EosTokenId::Single(-1)),
            torch_dtype: Some("bfloat16".to_string()),
            dtype: None,
            use_sliding_window: false,
            layer_types: None,
            dual_chunk_attention_config: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model: PathBuf,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    pub gpu_memory_utilization: f64,
    pub tensor_parallel_size: usize,
    pub enforce_eager: bool,
    pub hf_config: HfConfig,
    pub eos: i64,
    pub kvcache_block_size: usize,
    pub num_kvcache_blocks: isize,
    pub kv_allocation: KvAllocation,
    pub kv_admission: bool,
    pub scheduler_policy: SchedulerPolicy,
    pub max_consecutive_decodes: usize,
    pub decode_prefill_token_budget: usize,
    pub target_tpot_s: f64,
    pub prefill_max_wait_s: f64,
    pub adaptive_chunk_sizes: Vec<usize>,
}

impl Config {
    pub fn from_model_dir(model: impl Into<PathBuf>) -> Result<Self> {
        let model = model.into();
        if !model.is_dir() {
            bail!("Model path is not a directory: {}", model.display());
        }
        let hf_config = HfConfig::from_model_dir(&model)?;
        // Default to -1 so tokenizer.eos_token_id takes precedence over config.json (matching Python).
        let mut cfg = Self {
            model,
            max_num_batched_tokens: 16384,
            max_num_seqs: 512,
            max_model_len: 4096,
            gpu_memory_utilization: 0.9,
            tensor_parallel_size: 1,
            enforce_eager: false,
            hf_config,
            eos: -1,
            kvcache_block_size: 256,
            num_kvcache_blocks: -1,
            kv_allocation: KvAllocation::Full,
            kv_admission: false,
            scheduler_policy: SchedulerPolicy::PrefillFirst,
            max_consecutive_decodes: 1,
            decode_prefill_token_budget: 1024,
            target_tpot_s: 0.1,
            prefill_max_wait_s: 0.5,
            adaptive_chunk_sizes: vec![256, 512, 1024, 2048],
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&mut self) -> Result<()> {
        if self.kvcache_block_size == 0 || self.kvcache_block_size % 256 != 0 {
            bail!(
                "kvcache_block_size must be a positive multiple of 256 (got {})",
                self.kvcache_block_size
            );
        }
        self.validate_common()
    }

    pub fn validate_common(&mut self) -> Result<()> {
        if !(1..=8).contains(&self.tensor_parallel_size) {
            bail!(
                "tensor_parallel_size must be in 1..=8 (got {})",
                self.tensor_parallel_size
            );
        }
        let hf = &self.hf_config;
        let expected_arch = match hf.model_type.as_str() {
            "qwen2" => "Qwen2ForCausalLM",
            "qwen3" => "Qwen3ForCausalLM",
            other => bail!("Unsupported model_type: {other}"),
        };
        if hf.architectures.as_slice() != [expected_arch] {
            bail!("Unsupported architecture: {:?}", hf.architectures);
        }
        for (name, val) in [
            ("num_attention_heads", hf.num_attention_heads),
            ("num_key_value_heads", hf.num_key_value_heads),
            ("vocab_size", hf.vocab_size),
            ("intermediate_size", hf.intermediate_size),
        ] {
            if val % self.tensor_parallel_size != 0 {
                bail!(
                    "{name} ({val}) must be divisible by tensor_parallel_size={}",
                    self.tensor_parallel_size
                );
            }
        }
        if hf.use_sliding_window
            || hf
                .layer_types
                .as_ref()
                .is_some_and(|lt| lt.iter().any(|t| t != "full_attention"))
        {
            bail!("Sliding/hybrid attention is not implemented");
        }
        let rope_type = hf
            .effective_rope_config()
            .and_then(|o| o.get("rope_type").or_else(|| o.get("type")))
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        if rope_type != "default" || hf.dual_chunk_attention_config.is_some() {
            bail!("Scaled RoPE and dual chunk attention are not implemented");
        }
        if self.max_num_batched_tokens < 1 || self.max_num_seqs < 1 || self.max_model_len < 1 {
            bail!("Token, sequence and context limits must be positive");
        }
        if !(self.gpu_memory_utilization.is_finite()
            && self.gpu_memory_utilization > 0.0
            && self.gpu_memory_utilization <= 1.0)
        {
            bail!("gpu_memory_utilization must be in (0, 1]");
        }
        if self.num_kvcache_blocks != -1 && self.num_kvcache_blocks < 1 {
            bail!("KV block cap must be positive or -1 for automatic capacity");
        }
        if self.max_consecutive_decodes < 1 || self.decode_prefill_token_budget < 1 {
            bail!("Decode limit and token budget must be positive");
        }
        if !self.target_tpot_s.is_finite()
            || self.target_tpot_s <= 0.0
            || !self.prefill_max_wait_s.is_finite()
            || self.prefill_max_wait_s <= 0.0
        {
            bail!("TPOT target and prefill wait bound must be finite and positive");
        }
        if self.adaptive_chunk_sizes.is_empty() || self.adaptive_chunk_sizes.iter().any(|&n| n == 0)
        {
            bail!("Adaptive chunk sizes must be positive");
        }
        self.max_model_len = self.max_model_len.min(self.hf_config.max_position_embeddings);
        Ok(())
    }

    /// Lightweight config for unit tests (matches tests/conftest.py).
    pub fn for_test() -> Self {
        Self {
            model: PathBuf::from("."),
            max_num_batched_tokens: 8,
            max_num_seqs: 8,
            max_model_len: 256,
            gpu_memory_utilization: 0.9,
            tensor_parallel_size: 1,
            enforce_eager: true,
            hf_config: HfConfig::dummy(100),
            eos: -1,
            kvcache_block_size: 4,
            num_kvcache_blocks: 128,
            kv_allocation: KvAllocation::Full,
            kv_admission: false,
            scheduler_policy: SchedulerPolicy::PrefillFirst,
            max_consecutive_decodes: 2,
            decode_prefill_token_budget: 4,
            target_tpot_s: 0.1,
            prefill_max_wait_s: 0.5,
            adaptive_chunk_sizes: vec![2, 4, 8],
        }
    }
}
