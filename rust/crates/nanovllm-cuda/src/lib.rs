pub mod ffi;
pub mod model;
pub mod runner;

pub use ffi::{NcclComm, PinnedBuf, ZeroablePod};
pub use runner::CudaModelRunner;

use anyhow::{bail, Result};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Arc;
use uuid::Uuid;

use nanovllm_core::config::Config;
use nanovllm_core::engine::{LLMEngine, ModelRunner};
use nanovllm_core::ipc::ShmChannel;
use nanovllm_core::sequence::Sequence;
use nanovllm_core::tokenizer::{HfTokenizer, TokenizerBackend};

fn reap_children(children: &mut [Child], force_kill: bool) {
    for child in children.iter_mut() {
        if force_kill {
            let _ = child.kill();
        }
        let _ = child.wait();
    }
}

fn check_children_alive(children: &mut [Child]) -> Result<()> {
    for (idx, child) in children.iter_mut().enumerate() {
        if let Some(status) = child.try_wait()? {
            bail!("TP worker rank {} exited unexpectedly with {status}", idx + 1);
        }
    }
    Ok(())
}

/// Wrapper owning Rank-0 `CudaModelRunner` plus spawned TP worker child processes (if TP > 1).
pub struct DistributedCudaRunner {
    inner: CudaModelRunner,
    children: Vec<Child>,
    nccl_id_file: Option<PathBuf>,
    exited: bool,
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
                exited: false,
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
        let shm_name = format!(
            "nanovllm-rs-{}-{}",
            std::process::id(),
            &Uuid::new_v4().simple().to_string()[..12]
        );
        let shm = ShmChannel::create(&shm_name, tp)?;

        let id_file = std::env::temp_dir().join(format!("{shm_name}.nccl"));
        std::fs::write(&id_file, uid)?;

        // Guard ensures any partially spawned workers & temp NCCL ID file are cleaned up on error.
        struct LaunchGuard {
            children: Vec<Child>,
            id_file: Option<PathBuf>,
        }
        impl Drop for LaunchGuard {
            fn drop(&mut self) {
                reap_children(&mut self.children, true);
                if let Some(ref path) = self.id_file {
                    let _ = std::fs::remove_file(path);
                }
            }
        }

        let mut guard = LaunchGuard {
            children: Vec::with_capacity(tp - 1),
            id_file: Some(id_file.clone()),
        };

        let exe = std::env::current_exe()?;
        let parent_pid = std::process::id().to_string();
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
                .arg("--parent-pid")
                .arg(&parent_pid)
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
                .arg("--kvcache-block-size")
                .arg(config.kvcache_block_size.to_string())
                .args(if config.enforce_eager {
                    vec!["--eager"]
                } else {
                    vec![]
                })
                .spawn()?;
            guard.children.push(child);
        }

        let mut inner = CudaModelRunner::new(config, 0, Some(&uid), Some(shm))?;
        // All workers have now opened SHM & completed NCCL init; unlink SHM name and remove
        // the temporary NCCL ID file early so crashes/SIGKILL leave no stale files behind.
        inner.unlink_shm_early();
        if let Some(path) = guard.id_file.take() {
            let _ = std::fs::remove_file(path);
        }

        let children = std::mem::take(&mut guard.children);
        Ok(Self {
            inner,
            children,
            nccl_id_file: None,
            exited: false,
        })
    }

    pub fn runner(&self) -> &CudaModelRunner {
        &self.inner
    }
}

impl ModelRunner for DistributedCudaRunner {
    fn run(&mut self, seqs: &[&Sequence], is_prefill: bool) -> Result<Vec<u32>> {
        let children = &mut self.children;
        self.inner
            .run_with_peer_check(seqs, is_prefill, || check_children_alive(children))
    }

    fn exit(&mut self) -> Result<()> {
        if self.exited {
            return Ok(());
        }
        self.exited = true;
        let res = self.inner.exit();
        reap_children(&mut self.children, false);
        if let Some(ref path) = self.nccl_id_file.take() {
            let _ = std::fs::remove_file(path);
        }
        res
    }
}

impl Drop for DistributedCudaRunner {
    fn drop(&mut self) {
        if !self.exited {
            self.exited = true;
            let _ = self.inner.exit();
            reap_children(&mut self.children, true);
            if let Some(ref path) = self.nccl_id_file.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

pub fn create_cuda_engine(mut config: Config) -> Result<LLMEngine<DistributedCudaRunner>> {
    let tokenizer: Arc<dyn TokenizerBackend> = Arc::new(HfTokenizer::from_model_dir(&config.model)?);
    if config.eos < 0 {
        if let Some(eos) = tokenizer.eos_token_id() {
            config.eos = eos;
        } else if let Some(ref hf_eos) = config.hf_config.eos_token_id {
            config.eos = hf_eos.primary();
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
