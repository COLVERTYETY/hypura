mod cli;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "hypura", version, about = "Storage-tier-aware LLM inference scheduler")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run hardware profiler and save results
    Profile {
        /// Force re-profiling even if a recent profile exists
        #[arg(long)]
        force: bool,
    },
    /// Show performance estimate for a model without loading it
    Estimate {
        /// Path to model file or HuggingFace model ID
        model: String,
    },
    /// Load model with tiered scheduling and run inference
    Run {
        /// Path to model file
        model: String,
        /// Maximum context length
        #[arg(long, default_value = "4096")]
        context: u32,
        /// Single prompt (non-interactive mode)
        #[arg(long)]
        prompt: Option<String>,
        /// Interactive chat mode
        #[arg(long)]
        interactive: bool,
        /// Maximum tokens to generate
        #[arg(long, default_value = "512")]
        max_tokens: u32,
        /// Sampling temperature (set 0 for greedy / deterministic)
        #[arg(long)]
        temperature: Option<f32>,
        /// Top-k sampler cutoff
        #[arg(long)]
        top_k: Option<i32>,
        /// Sampler RNG seed (only matters when temperature > 0)
        #[arg(long)]
        seed: Option<u32>,
        /// Override n_batch (max tokens per llama_decode call). Useful for
        /// matching stock llama-simple semantics on identity tests.
        #[arg(long)]
        n_batch: Option<u32>,
    },
    /// Start Ollama-compatible API server
    Serve {
        /// Path to model file
        model: String,
        /// Host to bind to
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to bind to
        #[arg(long, default_value = "8080")]
        port: u16,
        /// Maximum context length
        #[arg(long, default_value = "4096")]
        context: u32,
    },
    /// Benchmark tok/s: Hypura scheduling vs naive mmap
    Bench {
        /// Path to model file
        model: String,
        /// Also benchmark with naive mmap for comparison
        #[arg(long)]
        baseline: bool,
        /// Maximum context length
        #[arg(long, default_value = "2048")]
        context: u32,
        /// Tokens to generate per run
        #[arg(long, default_value = "128")]
        max_tokens: u32,
        /// Prompt text
        #[arg(long)]
        prompt: Option<String>,
        /// Construct a synthetic prompt of approximately N tokens by
        /// repeating a base phrase. Mutually exclusive with --prompt.
        /// Used by the prefill/decode sweep matrix (findings.md §15).
        #[arg(long)]
        prompt_tokens: Option<u32>,
        /// Force unsafe operations (e.g. baseline with model larger than RAM)
        #[arg(long)]
        force: bool,
        /// E4.3: override `n_batch` (max tokens per `llama_decode` call).
        /// Affects prefill batching: a 2048-token prompt with n_batch=512
        /// runs 4 forward passes; n_batch=2048 runs 1. Larger batches
        /// reduce per-batch overhead at the cost of larger compute-buffer
        /// reservation (scales ~quadratically with attention).
        #[arg(long)]
        n_batch: Option<u32>,
    },
    /// Print model metadata, tensor list, and placement plan
    Inspect {
        /// Path to model file
        model: String,
        /// Show individual tensor details
        #[arg(long)]
        tensors: bool,
        /// Run a KV-capacity feasibility audit. When all three are
        /// supplied (max_tokens + prompt_tokens + check_context),
        /// prints whether the configuration fits and remediation
        /// hints if not. See findings.md §15.7.
        #[arg(long)]
        check_max_tokens: Option<u32>,
        #[arg(long)]
        check_prompt_tokens: Option<u32>,
        #[arg(long, default_value = "4096")]
        check_context: u32,
    },
    /// Low-level NVMe I/O microbenchmark (diagnostic)
    Iobench {
        /// Path to a GGUF model file
        model: String,
        /// Amount of data to read in each test (GiB)
        #[arg(long, default_value = "1.0")]
        read_gb: f64,
    },
    /// (MoE only) Reorganize expert layout on disk for sequential access
    Optimize {
        /// Path to model file
        model: String,
    },
    /// Inspect or edit the Intel-port deviation config (~/.hypura/config.toml)
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Stress model/context/backend teardown order (SYCL diagnostics)
    TeardownStress {
        /// Path to model file
        model: String,
        /// Number of init/load/destroy cycles
        #[arg(long, default_value = "5")]
        cycles: u32,
        /// Context length for the stress context
        #[arg(long, default_value = "512")]
        context: u32,
        /// Batch size passed to llama context
        #[arg(long, default_value = "128")]
        batch: u32,
        /// Thread count passed to llama context
        #[arg(long, default_value = "4")]
        threads: i32,
        /// n_gpu_layers used for model load
        #[arg(long, default_value = "99")]
        n_gpu_layers: i32,
        /// Use mmap during model load
        #[arg(long, default_value_t = true)]
        use_mmap: bool,
        /// Run one decode operation inside each cycle
        #[arg(long, default_value_t = false)]
        decode_smoke: bool,
        /// Attach a no-op cb_eval callback to context construction
        #[arg(long, default_value_t = false)]
        with_callback: bool,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Print the resolved deviation set with per-layer provenance
    Show,
    /// Print the path to the config file
    Path,
    /// Set a single key in the config file
    Set {
        /// Key name (e.g. `iopool_workers`, `placement_cost_model`)
        key: String,
        /// Value to assign
        value: String,
    },
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("HYPURA_LOG")
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Intel-port deviation flags. Default = upstream-faithful. Phase 8
    // measurements set HYPURA_PLACEMENT_MODEL / HYPURA_IOPOOL_WORKERS /
    // HYPURA_KV_PINNING to compare upstream vs Intel-specific behavior.
    let deviations = hypura::config::IntelDeviations::resolve();
    if deviations.has_deviations() {
        tracing::warn!("running with Intel-port deviations: {:?}", deviations);
    }
    // TODO(phase8): thread `deviations` into the placement solver, IoPool,
    // and KV-cache setup as those subsystems gain the Intel* code paths.
    let _ = deviations;

    let cli = Cli::parse();

    match cli.command {
        Commands::Profile { force } => cli::profile::run(force),
        Commands::Estimate { model } => cli::estimate::run(&model),
        Commands::Run {
            model,
            context,
            prompt,
            interactive,
            max_tokens,
            temperature,
            top_k,
            seed,
            n_batch,
        } => cli::run::run(
            &model,
            context,
            prompt.as_deref(),
            interactive,
            max_tokens,
            temperature,
            top_k,
            seed,
            n_batch,
        ),
        Commands::Serve { model, host, port, context } => cli::serve::run(&model, &host, port, context),
        Commands::Bench {
            model,
            baseline,
            context,
            max_tokens,
            prompt,
            prompt_tokens,
            force,
            n_batch,
        } => cli::bench::run(&model, baseline, context, max_tokens, prompt.as_deref(), prompt_tokens, force, n_batch),
        Commands::Inspect {
            model,
            tensors,
            check_max_tokens,
            check_prompt_tokens,
            check_context,
        } => cli::inspect::run(
            &model,
            tensors,
            check_max_tokens,
            check_prompt_tokens,
            check_context,
        ),
        Commands::Iobench { model, read_gb } => cli::iobench::run(&model, read_gb),
        Commands::Optimize { model } => cli::optimize::run(&model),
        Commands::Config { action } => match action {
            ConfigAction::Show => cli::config::run_show(),
            ConfigAction::Path => cli::config::run_path(),
            ConfigAction::Set { key, value } => cli::config::run_set(&key, &value),
        },
        Commands::TeardownStress {
            model,
            cycles,
            context,
            batch,
            threads,
            n_gpu_layers,
            use_mmap,
            decode_smoke,
            with_callback,
        } => cli::teardown::run(
            &model,
            cycles,
            context,
            batch,
            threads,
            n_gpu_layers,
            use_mmap,
            decode_smoke,
            with_callback,
        ),
    }
}
