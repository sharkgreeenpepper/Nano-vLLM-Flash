use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use crate::config::HfConfig;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackedTarget {
    /// Direct weight copy (no packing).
    Direct(String),
    /// Packed into `qkv_proj` with shard `"q" | "k" | "v"`.
    Qkv { target_name: String, shard: char },
    /// Packed into `gate_up_proj` with shard `0` (gate) or `1` (up).
    GateUp { target_name: String, shard: usize },
}

#[derive(Debug, Clone)]
pub struct WeightLoadReport {
    pub loaded_tensors: usize,
    pub expected_tensors: usize,
    pub missing: Vec<String>,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Build the exact set of expected HuggingFace checkpoint tensor names for Qwen2 / Qwen3.
pub fn expected_qwen_tensors(hf: &HfConfig) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    set.insert("model.embed_tokens.weight".to_string());
    set.insert("model.norm.weight".to_string());
    set.insert("lm_head.weight".to_string());
    for i in 0..hf.num_hidden_layers {
        let p = format!("model.layers.{i}");
        set.insert(format!("{p}.input_layernorm.weight"));
        set.insert(format!("{p}.post_attention_layernorm.weight"));
        set.insert(format!("{p}.self_attn.q_proj.weight"));
        set.insert(format!("{p}.self_attn.k_proj.weight"));
        set.insert(format!("{p}.self_attn.v_proj.weight"));
        set.insert(format!("{p}.self_attn.o_proj.weight"));
        if hf.qkv_bias() {
            set.insert(format!("{p}.self_attn.q_proj.bias"));
            set.insert(format!("{p}.self_attn.k_proj.bias"));
            set.insert(format!("{p}.self_attn.v_proj.bias"));
        }
        if hf.qk_norm() {
            set.insert(format!("{p}.self_attn.q_norm.weight"));
            set.insert(format!("{p}.self_attn.k_norm.weight"));
        }
        set.insert(format!("{p}.mlp.gate_proj.weight"));
        set.insert(format!("{p}.mlp.up_proj.weight"));
        set.insert(format!("{p}.mlp.down_proj.weight"));
    }
    set
}

pub fn map_packed_weight(weight_name: &str) -> PackedTarget {
    let parts: Vec<&str> = weight_name.split('.').collect();
    if parts.len() >= 2 {
        let module = parts[parts.len() - 2];
        let suffix = parts[parts.len() - 1];
        let prefix = parts[..parts.len() - 2].join(".");
        match module {
            "q_proj" => {
                return PackedTarget::Qkv {
                    target_name: format!("{prefix}.qkv_proj.{suffix}"),
                    shard: 'q',
                }
            }
            "k_proj" => {
                return PackedTarget::Qkv {
                    target_name: format!("{prefix}.qkv_proj.{suffix}"),
                    shard: 'k',
                }
            }
            "v_proj" => {
                return PackedTarget::Qkv {
                    target_name: format!("{prefix}.qkv_proj.{suffix}"),
                    shard: 'v',
                }
            }
            "gate_proj" => {
                return PackedTarget::GateUp {
                    target_name: format!("{prefix}.gate_up_proj.{suffix}"),
                    shard: 0,
                }
            }
            "up_proj" => {
                return PackedTarget::GateUp {
                    target_name: format!("{prefix}.gate_up_proj.{suffix}"),
                    shard: 1,
                }
            }
            _ => {}
        }
    }
    PackedTarget::Direct(weight_name.to_string())
}

/// Memory-map every `*.safetensors` file in `model_dir`, validate index & tensor inventory,
/// and stream each raw tensor view to `on_tensor`.
pub fn load_safetensors_dir<F>(
    model_dir: &Path,
    hf: &HfConfig,
    mut on_tensor: F,
) -> Result<WeightLoadReport>
where
    F: FnMut(&str, PackedTarget, &TensorView<'_>) -> Result<()>,
{
    let expected = expected_qwen_tensors(hf);
    let mut files: Vec<PathBuf> = fs::read_dir(model_dir)
        .with_context(|| format!("Failed to read model dir {}", model_dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("No safetensors weights in {}", model_dir.display());
    }

    let index_path = model_dir.join("model.safetensors.index.json");
    let weight_map: Option<HashMap<String, String>> = if index_path.exists() {
        let raw = fs::read_to_string(&index_path)?;
        let idx: SafetensorsIndex = serde_json::from_str(&raw)?;
        let file_names: HashSet<String> = files
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
            .collect();
        let idx_files: HashSet<String> = idx.weight_map.values().cloned().collect();
        if file_names != idx_files {
            bail!("Checkpoint shards do not match the safetensors index");
        }
        Some(idx.weight_map)
    } else {
        None
    };

    let mut seen: BTreeSet<String> = BTreeSet::new();
    for file_path in &files {
        let basename = file_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let file = File::open(file_path)
            .with_context(|| format!("Failed to open {}", file_path.display()))?;
        // SAFETY: checkpoint files are immutable read-only weight shards.
        let mmap = unsafe { Mmap::map(&file)? };
        let tensors = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("Failed to parse safetensors {}", file_path.display()))?;
        for name in tensors.names() {
            if seen.contains(name) || !expected.contains(name) {
                bail!("Duplicate or unexpected checkpoint tensor: {name}");
            }
            if let Some(ref wm) = weight_map {
                if wm.get(name).map(String::as_str) != Some(basename) {
                    bail!("Tensor {name} does not match checkpoint index");
                }
            }
            seen.insert(name.to_string());
            let view = tensors.tensor(name)?;
            if view.dtype() != Dtype::BF16 && view.dtype() != Dtype::F32 && view.dtype() != Dtype::F16
            {
                bail!("Unsupported tensor dtype {:?} for {name}", view.dtype());
            }
            let target = map_packed_weight(name);
            on_tensor(name, target, &view)?;
        }
    }

    let mut missing: Vec<String> = expected.difference(&seen).cloned().collect();
    if missing.len() == 1
        && missing[0] == "lm_head.weight"
        && hf.tie_word_embeddings
        && seen.contains("model.embed_tokens.weight")
    {
        missing.clear();
    }
    if !missing.is_empty() {
        bail!("Missing checkpoint tensors: {:?}", missing);
    }
    if let Some(ref wm) = weight_map {
        let idx_keys: BTreeSet<String> = wm.keys().cloned().collect();
        if seen != idx_keys {
            bail!("Checkpoint tensor keys do not match the index");
        }
    }

    Ok(WeightLoadReport {
        loaded_tensors: seen.len(),
        expected_tensors: if hf.tie_word_embeddings && !seen.contains("lm_head.weight") {
            expected.len() - 1
        } else {
            expected.len()
        },
        missing,
    })
}
