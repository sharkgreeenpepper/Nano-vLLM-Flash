use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use nanovllm_core::config::{Config, KvAllocation, SchedulerPolicy};
use nanovllm_core::ipc::ShmChannel;
use nanovllm_core::{PromptInput, SamplingParams};
use nanovllm_cuda::{create_cuda_engine, CudaModelRunner};
use nanovllm_server::{create_router, InferenceWorker};

#[derive(Parser)]
#[command(name = "nanovllm-rs", about = "Rust + CUDA/cuBLASLt/NCCL Nano-vLLM-Flash engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Clone)]
struct EngineArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value = "decode_aware")]
    policy: String,
    #[arg(long, default_value_t = 1)]
    tp: usize,
    #[arg(long)]
    eager: bool,
    #[arg(long, default_value_t = 16)]
    max_seqs: usize,
    #[arg(long, default_value_t = 2048)]
    budget: usize,
    #[arg(long, default_value_t = 3)]
    decode_limit: usize,
    #[arg(long, default_value_t = 2048)]
    decode_prefill_budget: usize,
    #[arg(long, default_value_t = 0.1)]
    target_tpot: f64,
    #[arg(long, default_value_t = 0.5)]
    prefill_max_wait: f64,
    #[arg(long, default_value_t = 0.7)]
    memory_utilization: f64,
    #[arg(long, default_value_t = 4096)]
    max_model_len: usize,
    #[arg(long, default_value_t = -1)]
    kv_blocks: isize,
    #[arg(long, default_value = "full")]
    kv_allocation: String,
    #[arg(long)]
    kv_admission: bool,
}

impl EngineArgs {
    fn to_config(&self) -> Result<Config> {
        let mut cfg = Config::from_model_dir(&self.model)?;
        cfg.scheduler_policy = SchedulerPolicy::from_cli(&self.policy)?;
        cfg.tensor_parallel_size = self.tp;
        cfg.enforce_eager = self.eager;
        cfg.max_num_seqs = self.max_seqs;
        cfg.max_num_batched_tokens = self.budget;
        cfg.max_consecutive_decodes = self.decode_limit;
        cfg.decode_prefill_token_budget = self.decode_prefill_budget;
        cfg.target_tpot_s = self.target_tpot;
        cfg.prefill_max_wait_s = self.prefill_max_wait;
        cfg.gpu_memory_utilization = self.memory_utilization;
        cfg.max_model_len = self.max_model_len;
        cfg.num_kvcache_blocks = self.kv_blocks;
        cfg.kv_allocation = match self.kv_allocation.as_str() {
            "full" => KvAllocation::Full,
            "incremental" => KvAllocation::Incremental,
            other => anyhow::bail!("kv_allocation must be full or incremental (got {other})"),
        };
        cfg.kv_admission = self.kv_admission;
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Run offline batched generation directly on GPU.
    Generate {
        #[command(flatten)]
        engine: EngineArgs,
        #[arg(long, required = true)]
        prompt: Vec<String>,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long)]
        ignore_eos: bool,
    },
    /// Run the Axum HTTP/SSE online inference server.
    Serve {
        #[command(flatten)]
        engine: EngineArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value_t = 256)]
        max_pending: usize,
    },
    /// Internal worker process spawned by Rank 0 when TP > 1.
    TpWorker {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        rank: usize,
        #[arg(long)]
        world_size: usize,
        #[arg(long)]
        shm_name: String,
        #[arg(long)]
        nccl_id_file: PathBuf,
        #[arg(long)]
        parent_pid: Option<u32>,
        #[arg(long, default_value_t = 16)]
        max_seqs: usize,
        #[arg(long, default_value_t = 2048)]
        budget: usize,
        #[arg(long, default_value_t = 4096)]
        max_model_len: usize,
        #[arg(long, default_value_t = 0.7)]
        memory_utilization: f64,
        #[arg(long, default_value_t = -1)]
        kv_blocks: isize,
        #[arg(long, default_value_t = 256)]
        kvcache_block_size: usize,
        #[arg(long)]
        eager: bool,
    },
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => { tracing::info!("Received SIGINT, shutting down..."); }
        _ = terminate => { tracing::info!("Received SIGTERM, shutting down..."); }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Generate {
            engine: engine_args,
            prompt,
            temperature,
            max_tokens,
            ignore_eos,
        } => {
            // Validate CLI/sampling arguments BEFORE allocating GPU memory and loading weights.
            let sp = SamplingParams::new(temperature, max_tokens, ignore_eos)?;
            let cfg = engine_args.to_config()?;
            let t_init = Instant::now();
            let mut engine = create_cuda_engine(cfg)?;
            let init_s = t_init.elapsed().as_secs_f64();

            let params = vec![sp; prompt.len()];
            let inputs: Vec<PromptInput> = prompt.iter().cloned().map(PromptInput::Text).collect();

            let t_gen = Instant::now();
            let outputs = engine.generate(inputs, params)?;
            let gen_s = t_gen.elapsed().as_secs_f64();
            let total_tokens: usize = outputs.iter().map(|o| o.token_ids.len()).sum();

            for (i, (p, out)) in prompt.iter().zip(outputs.iter()).enumerate() {
                println!("=== Prompt #{i} ===");
                println!("Prompt: {p}");
                println!("Output: {}", out.text);
                println!("Tokens ({}): {:?}", out.token_ids.len(), out.token_ids);
            }
            println!(
                "\n[Stats] init={init_s:.2}s | gen={gen_s:.3}s | total_tokens={total_tokens} | throughput={:.1} tok/s",
                total_tokens as f64 / gen_s.max(1e-9)
            );
            engine.exit()?;
        }
        Commands::Serve {
            engine: engine_args,
            host,
            port,
            max_pending,
        } => {
            let cfg = engine_args.to_config()?;
            let worker = InferenceWorker::start(move || create_cuda_engine(cfg), max_pending).await?;
            let app = create_router(Arc::clone(&worker));
            // Tuple bind supports IPv4, IPv6 (e.g. ::1), and hostnames cleanly.
            let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
            let addr = listener.local_addr()?;
            tracing::info!("Listening on http://{addr}");
            let shutdown_worker = Arc::clone(&worker);
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    wait_for_shutdown_signal().await;
                    // Stop the worker BEFORE axum waits on active SSE connections so in-flight
                    // streams immediately receive their terminal cancelled event and close.
                    shutdown_worker.stop().await;
                })
                .await?;
            worker.stop().await;
        }
        Commands::TpWorker {
            model,
            rank,
            world_size,
            shm_name,
            nccl_id_file,
            parent_pid,
            max_seqs,
            budget,
            max_model_len,
            memory_utilization,
            kv_blocks,
            kvcache_block_size,
            eager,
        } => {
            #[cfg(target_os = "linux")]
            unsafe {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                if let Some(expected_ppid) = parent_pid {
                    if (libc::getppid() as u32) != expected_ppid {
                        anyhow::bail!("Parent process {expected_ppid} exited before TP worker startup");
                    }
                }
            }

            let mut cfg = Config::from_model_dir(&model)?;
            cfg.tensor_parallel_size = world_size;
            cfg.max_num_seqs = max_seqs;
            cfg.max_num_batched_tokens = budget;
            cfg.max_model_len = max_model_len;
            cfg.gpu_memory_utilization = memory_utilization;
            cfg.num_kvcache_blocks = kv_blocks;
            cfg.kvcache_block_size = kvcache_block_size;
            cfg.enforce_eager = eager;
            cfg.validate()?;

            let raw_id = std::fs::read(&nccl_id_file)?;
            let uid: [u8; 128] = raw_id
                .try_into()
                .map_err(|_| anyhow::anyhow!("Invalid NCCL unique ID file length"))?;
            let shm = ShmChannel::open(&shm_name, rank, world_size)?;
            let mut runner = CudaModelRunner::new(&mut cfg, rank, Some(&uid), Some(shm))?;
            runner.run_tp_worker_loop(parent_pid)?;
        }
    }
    Ok(())
}
