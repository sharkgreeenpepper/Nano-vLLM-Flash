pub mod ffi;
pub mod model;
pub mod runner;

pub use ffi::{NcclComm, PinnedBuf};
pub use runner::CudaModelRunner;

use anyhow::{bail, Result};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Arc;

use nanovllm_core::config::Config;
use nanovllm_core::engine::{LLMEngine, ModelRunner};
use nanovllm_core::ipc::ShmChannel;
use nanovllm_core::sequence::Sequence;
use nanovllm_core::tokenizer::{HfTokenizer, TokenizerBackend};

/// Wrapper owning Rank-0 `CudaModelRunner` plus spawned TP worker child processes (if TP > 1).
pub struct DistributedCudaRunner {
    inner: CudaModelRunner,
    children: Vec<Child>,
    nccl_id_file: Option<PathBuf>,
}

impl DistributedCudaRunner {
    pub fn launch(config: &mut Config) -> Result<Self> {
        let tp = config.tensor_parallel_size;
        if tp == 1 {
            let inner = CudaModelRunner::new(config, 0, None, None)?;
            return Ok(Self {
                inner,
                children: Vec::new(),
                nccl_id_file: None,
            });
        }

        if !NcclComm::available() {
            bail!("Tensor parallelism (TP={tp}) requires NCCL support compiled into nanovllm-cuda");
        }
        let mut dev_count = 0i32;
        ffi::check(unsafe { ffi::nv_device_count(&mut dev_count) }, "nv_device_count")?;
        if (dev_count as usize) < tp {
            bail!("Requested tensor_parallel_size={tp}, but only {dev_count} CUDA device(s) visible");
        }

        let uid = NcclComm::unique_id()?;
        let shm_name = format!("nanovllm-rs-{}", std::process::id());
        let shm = ShmChannel::create(&shm_name, tp)?;

        let id_file = std::env::temp_dir().join(format!("{shm_name}.nccl"));
        std::fs::write(&id_file, uid)?;

        let exe = std::env::current_exe()?;
        let mut children = Vec::with_capacity(tp - 1);
        for rank in 1..tp {
            let child = Command::new(&exe)
                .arg("tp-worker")
                .arg("--model")
                .arg(&config.model)
                .arg("--rank")
                .arg(rank.to_string())
                .arg("--world-size")
                .arg(tp.to_string())
                .arg("--shm-name")
                .arg(&shm_name)
                .arg("--nccl-id-file")
                .arg(&id_file)
                .arg("--max-seqs")
                .arg(config.max_num_seqs.to_string())
                .arg("--budget")
                .arg(config.max_num_batched_tokens.to_string())
                .arg("--max-model-len")
                .arg(config.max_model_len.to_string())
                .arg("--memory-utilization")
                .arg(config.gpu_memory_utilization.to_string())
                .arg("--kv-blocks")
                .arg(config.num_kvcache_blocks.to_string())
                .args(if config.enforce_eager {
                    vec!["--eager"]
                } else {
                    vec![]
                })
                .spawn()?;
            children.push(child);
        }

        let inner = CudaModelRunner::new(config, 0, Some(&uid), Some(shm))?;
        Ok(Self {
            inner,
            children,
            nccl_id_file: Some(id_file),
        })
    }

    pub fn runner(&self) -> &CudaModelRunner {
        &self.inner
    }
}

impl ModelRunner for DistributedCudaRunner {
    fn run(&mut self, seqs: &[&Sequence], is_prefill: bool) -> Result<Vec<u32>> {
        self.inner.run(seqs, is_prefill)
    }

    fn exit(&mut self) -> Result<()> {
        let res = self.inner.exit();
        for child in &mut self.children {
            let _ = child.wait();
        }
        if let Some(ref path) = self.nccl_id_file {
            let _ = std::fs::remove_file(path);
        }
        res
    }
}

pub fn create_cuda_engine(mut config: Config) -> Result<LLMEngine<DistributedCudaRunner>> {
    let tokenizer: Arc<dyn TokenizerBackend> = Arc::new(HfTokenizer::from_model_dir(&config.model)?);
    if config.eos < 0 {
        if let Some(eos) = tokenizer.eos_token_id() {
            config.eos = eos;
        }
    }
    let runner = DistributedCudaRunner::launch(&mut config)?;
    tracing::info!(
        model = %config.model.display(),
        tp = config.tensor_parallel_size,
        kv_blocks = config.num_kvcache_blocks,
        kv_mib = runner.runner().kv_cache_bytes() / (1024 * 1024),
        params_mib = runner.runner().parameter_bytes() / (1024 * 1024),
        cuda_graph = !config.enforce_eager,
        "Initialized CUDA LLM engine"
    );
    Ok(LLMEngine::new(config, runner, tokenizer))
}
