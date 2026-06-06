use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::compute::ffi::*;
use crate::compute::nvme_backend::{
    build_override_patterns, eval_callback, HypuraBuftController, LayerStatus, PrefetchState,
};
use crate::model::gguf::GgufFile;
use crate::model::metadata::ModelMetadata;
use crate::model::tensor_role::TensorRole;
use crate::profiler::types::HardwareProfile;
use crate::scheduler::types::*;
use crate::telemetry::metrics::{TelemetryEmitter, TelemetryEvent};

/// A token emitted during generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedToken {
    pub text: String,
    pub token_id: i32,
    pub tok_per_sec: f64,
    pub is_eog: bool,
}

/// Configuration for an inference session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_threads: i32,
    pub sampling: SamplingParams,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_batch: 512,
            n_threads: num_performance_cores(),
            sampling: SamplingParams::default(),
        }
    }
}

/// Result returned after generation completes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub text: String,
    pub tokens_generated: u32,
    pub prompt_tokens: u32,
    pub tok_per_sec_avg: f64,
    pub prompt_eval_ms: f64,
    pub perf: PerfData,
    /// Per-run snapshot of NVMe streaming counters (D1). `None` for
    /// runs that did not use the streaming path (`generate_blocking`,
    /// or `generate_with_nvme_scheduling` on FullResident plans). The
    /// bench harness writes this to `phase8_logs/*.json` when present
    /// — that's the empirical baseline P2-D2 / P3-D2 hangs on.
    #[serde(default)]
    pub streaming: Option<crate::telemetry::metrics::StreamingSummary>,
    /// Time-to-first-token in milliseconds (cold-start cost). Includes
    /// all setup that happens between the sampler's first call and the
    /// first decoded token's piece being available. Reported separately
    /// from `tok_per_sec_avg` so long-context measurements can isolate
    /// cold-start from steady-state throughput.
    #[serde(default)]
    pub time_to_first_token_ms: f64,
    /// Steady-state decode tok/s, computed after dropping the first
    /// `warmup_tokens` of generated tokens. For runs where
    /// `tokens_generated <= warmup_tokens` this is 0.0.
    #[serde(default)]
    pub tok_per_sec_steady: f64,
    /// Number of warmup tokens dropped to compute `tok_per_sec_steady`.
    #[serde(default)]
    pub warmup_tokens: u32,
    /// Per-decode-token wall time in milliseconds. Indexed by
    /// generation order (token 0 is the first generated). Empty when
    /// the generator did not record per-token latencies. Useful for
    /// computing arbitrary percentiles / histograms after the fact.
    #[serde(default)]
    pub decode_token_ms: Vec<f64>,
    /// E4.0: per-prefill-batch wall time in milliseconds. Indexed by
    /// chunk order. Empty for runs that did not record per-batch
    /// timings. With `n_batch = 512` and a 2048-token prompt this
    /// has 4 entries. First entry typically dwarfs the rest because
    /// it includes cold-cache I/O; remaining entries reveal steady-
    /// state prefill rate independent of cold-start.
    #[serde(default)]
    pub prefill_batch_ms: Vec<f64>,
    /// E4.0: steady-state prefill tok/s, computed after dropping the
    /// first prefill batch (which is dominated by cold I/O). For runs
    /// with only one prefill batch, equals overall prefill rate.
    #[serde(default)]
    pub tok_per_sec_prefill_steady: f64,
    /// Number of prompt tokens that were satisfied by the persistent KV
    /// cache and did NOT require re-prefill.  Non-zero only when
    /// `HYPURA_KV_REUSE=on` and the new prompt shares a prefix with the
    /// previous request's cached token sequence.  The benchmark script
    /// and the serve-path logs use this to confirm KV reuse is active
    /// and to quantify the prefill saving per turn.
    #[serde(default)]
    pub kv_reuse_skipped_tokens: u32,
}

/// Persistent KV cache state for cross-request prefix reuse.
///
/// Enabled by `HYPURA_KV_REUSE=on`.  Stores the live `LlamaContext` and the
/// token IDs of the prompt portion that was last decoded into it.  On each new
/// request the handler finds the longest common prefix between the new prompt
/// and `cached_tokens`, truncates the KV back to that boundary with
/// `clear_kv_from`, then decodes only the incremental tokens.
///
/// This amortises the ~5-minute Mixtral prefill over multiple turns in the same
/// conversation when they share a common system-prompt / project-context prefix
/// — which is the normal opencode workload.  See findings.md §20.7 §4.
pub struct PersistentKvState {
    /// The live context kept between requests.
    pub ctx: LlamaContext,
    /// Token IDs currently resident in the KV cache (sequence 0, positions 0..cached_len).
    pub cached_tokens: Vec<i32>,
}

impl PersistentKvState {
    /// Length of the cached prefix in tokens.
    pub fn cached_len(&self) -> u32 {
        self.cached_tokens.len() as u32
    }

    /// Find the length of the longest common prefix between `new_tokens` and
    /// the cached tokens.  O(min(len)) scan; safe for large contexts.
    pub fn common_prefix_len(&self, new_tokens: &[i32]) -> usize {
        self.cached_tokens
            .iter()
            .zip(new_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Roll the KV back to `keep_len` tokens and discard the rest.
    /// Calling this with `keep_len == 0` clears the entire cache.
    pub fn truncate_to(&mut self, keep_len: usize) {
        if keep_len < self.cached_tokens.len() {
            self.ctx.clear_kv_from(keep_len as i32);
            self.cached_tokens.truncate(keep_len);
        }
    }
}

/// A loaded model that can serve multiple generation requests.
///
/// Holds the llama.cpp backend, model, and NVMe scheduling state.
/// Context + sampler are created fresh per request (cheap to create, expensive to keep).
pub struct LoadedModel {
    pub _backend: LlamaBackend,
    pub model: LlamaModel,
    pub config: InferenceConfig,
    pub n_gpu_layers: i32,
    pub model_name: String,
    // NVMe scheduling state (None when all tensors fit in GPU+RAM)
    _controller: Option<Box<HypuraBuftController>>,
    prefetch_state: Option<Arc<PrefetchState>>,
    keep_resident: bool,
    /// Optional cross-request KV prefix cache.  Populated on first request when
    /// `HYPURA_KV_REUSE=on`; the stored `LlamaContext` is reused on subsequent
    /// requests that share a common prompt prefix.
    pub persistent_kv: Option<PersistentKvState>,
}

// SAFETY: All access to LoadedModel is serialized under std::sync::Mutex
// and only happens from spawn_blocking threads.
unsafe impl Send for LoadedModel {}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        if let Some(ref state) = self.prefetch_state {
            state.stop_io_pool();
        }
    }
}

/// Parameters for `generate_from_loaded`.
pub struct GenerateFromLoadedParams<'a> {
    pub prompt: &'a str,
    pub sampling: &'a SamplingParams,
    pub token_tx: mpsc::UnboundedSender<GeneratedToken>,
    pub telemetry: Arc<TelemetryEmitter>,
}

/// Load a model once for repeated generation (server use case).
///
/// Extracts the model loading logic from `generate_with_nvme_scheduling` so the
/// heavy work (GGUF parse, placement, buffer setup, model load, prefetch init)
/// happens once at startup.
pub fn load_model(
    model_path: &Path,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
) -> anyhow::Result<LoadedModel> {
    let backend = LlamaBackend::init();

    let has_nvme = plan
        .tier_assignments
        .values()
        .any(|t| *t == StorageTier::Nvme);

    // Phase B1 (pretouch): for non-streaming modes (FullResident,
    // SparseMoeMmap), the OS page cache cold-start cost dominates
    // first-token latency. The Gemma 4 sweep showed b=24 first-run
    // at 8.12 tok/s vs warm 9.97 — a 20% penalty. Issue a
    // posix_fadvise(WILLNEED) on the whole file before libllama
    // mmaps it; the kernel populates the page cache asynchronously,
    // so by the time the first eval reads happen most pages are
    // already resident.
    //
    // Step 5: pretouch is HARMFUL on Linux + streaming modes when the
    // model exceeds RAM. The kernel issues readahead for ~30 GB of file
    // that cannot fit in a 16 GB budget; the readahead pages then
    // contend with the IoPool's explicit pread on the same NVMe queue,
    // and the kernel evicts the readahead before the IoPool reaches it.
    // Default-on stays for resident / mmap modes; streaming modes default
    // off unless the env explicitly sets it.
    let is_streaming_mode = matches!(
        plan.inference_mode,
        InferenceMode::ExpertStreaming
            | InferenceMode::DenseFfnStreaming
            | InferenceMode::FullStreaming
    );
    let pretouch_env = std::env::var("HYPURA_PRETOUCH").ok();
    let pretouch = match pretouch_env.as_deref() {
        Some(v) => v != "off" && v != "0" && v != "false",
        None => !is_streaming_mode, // default off for streaming, on otherwise
    };
    if pretouch {
        pretouch_file(model_path);
    } else if is_streaming_mode {
        tracing::info!(
            "pretouch skipped for streaming mode {:?} (set HYPURA_PRETOUCH=on to override)",
            plan.inference_mode
        );
    }

    // Derive model name from GGUF metadata or filename
    let model_name = gguf
        .get_string("general.name")
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            model_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".into())
        });

    if !has_nvme {
        let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
        return Ok(LoadedModel {
            _backend: backend,
            model,
            config: config.clone(),
            n_gpu_layers,
            model_name,
            _controller: None,
            prefetch_state: None,
            keep_resident: false,
            persistent_kv: None,
        });
    }

    // NVMe path: create custom buffer type
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    let model =
        LlamaModel::load_with_overrides(model_path, n_gpu_layers, true, overrides.as_ptr())?;

    let num_layers = model.n_layers() as u32;

    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine keep-resident mode
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();

    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100;
    let runtime_overhead: u64 = 5 * (1 << 29);
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30);

    let keep_resident = nvme_bytes > 0
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(headroom);

    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(6 * (1 << 30));

    if keep_resident {
        tracing::info!(
            "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
            total_ram as f64 / (1u64 << 30) as f64,
        );
    } else if nvme_bytes > 0 {
        tracing::info!(
            "NVMe streaming mode: {:.2} GB NVMe spill",
            nvme_bytes as f64 / (1u64 << 30) as f64,
        );
    }
    prefetch_state
        .keep_nvme_resident
        .store(keep_resident, std::sync::atomic::Ordering::Relaxed);

    // Start multi-threaded I/O pool. Upstream-adaptive default
    // `(num_performance_cores / 2).clamp(2, 4)` yields N=4 on M1 Max
    // (10 P-cores) and N=2 on Arrow Lake-U (4 P-cores), which matches
    // the findings.md §5.5.1 NVMe saturation point. Intel-port
    // deviation `HYPURA_IOPOOL_WORKERS=<N>` overrides for explicit
    // sweep / comparison runs (see hypura/src/config.rs).
    let num_io_workers = crate::config::IntelDeviations::resolve()
        .iopool_workers
        .unwrap_or_else(|| (num_performance_cores() as usize / 2).clamp(2, 4));
    prefetch_state.start_io_pool(num_io_workers)?;

    if should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
        );
    }

    // Initial NVMe prefetch
    prefetch_state.prefetch_all_nvme();

    if keep_resident {
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    Ok(LoadedModel {
        _backend: backend,
        model,
        config: config.clone(),
        n_gpu_layers,
        model_name,
        _controller: Some(controller),
        prefetch_state: Some(prefetch_state),
        keep_resident,
        persistent_kv: None,
    })
}

/// Generate text from a pre-loaded model.
///
/// Creates a fresh context + sampler per request. The model itself is reused.
/// Build a `LlamaContext` with the NVMe eval callback wired up (or a plain
/// context if no prefetch state is present).  The `PrefetchState` Arc is kept
/// alive by `LoadedModel.prefetch_state`; the raw pointer here is only used as
/// the cb_eval_user_data value that llama.cpp passes back on each layer eval.
fn make_context(loaded: &LoadedModel) -> anyhow::Result<LlamaContext> {
    let config = &loaded.config;
    if let Some(ref prefetch_state) = loaded.prefetch_state {
        let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;
        let ctx = LlamaContext::new_with_callback(
            &loaded.model,
            config.n_ctx,
            config.n_batch,
            config.n_threads,
            Some(eval_callback),
            state_ptr,
        )?;
        // Reconstruct the Arc to decrement refcount (Arc::into_raw incremented it;
        // the PrefetchState remains alive through LoadedModel.prefetch_state).
        unsafe {
            Arc::from_raw(state_ptr as *const PrefetchState);
        }
        Ok(ctx)
    } else {
        LlamaContext::new(&loaded.model, config.n_ctx, config.n_batch, config.n_threads)
    }
}

pub fn generate_from_loaded(
    loaded: &mut LoadedModel,
    params: GenerateFromLoadedParams<'_>,
) -> anyhow::Result<GenerationResult> {
    let GenerateFromLoadedParams {
        prompt,
        sampling,
        token_tx,
        telemetry,
    } = params;

    let kv_reuse = std::env::var("HYPURA_KV_REUSE")
        .map(|v| v == "on" || v == "1" || v == "true")
        .unwrap_or(false);

    let tokens = loaded.model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Track how many prompt tokens were served from the persistent KV cache
    // without re-prefill.  Populated inside the kv_reuse branch; stays 0
    // on the cold-start path or when KV reuse is disabled.
    let mut kv_reuse_skipped: u32 = 0;

    let config = &loaded.config;
    let mut sampler = LlamaSampler::new(sampling);
    let prompt_start = Instant::now();

    // Build (or reuse) the context and run prefill.
    // The KV-reuse path keeps the LlamaContext alive in `loaded.persistent_kv`
    // across requests.  On each request it finds the longest common prefix between
    // the new prompt and the cached tokens, rolls the KV back to that boundary,
    // and decodes only the incremental portion — amortising the expensive prefill
    // over successive conversation turns that share a system-prompt prefix.
    let (mut ctx, prompt_ms) = if kv_reuse {
        let common_len = loaded
            .persistent_kv
            .as_ref()
            .map(|kv| kv.common_prefix_len(&tokens))
            .unwrap_or(0);

        let existing_len = loaded
            .persistent_kv
            .as_ref()
            .map(|kv| kv.cached_len() as usize)
            .unwrap_or(0);

        if let Some(ref mut kv) = loaded.persistent_kv {
            // Roll back to the common prefix if the new prompt diverges
            if common_len < existing_len {
                kv.truncate_to(common_len);
                tracing::debug!(
                    "KV reuse: rolled back from {} to {} tokens (divergence at token {})",
                    existing_len,
                    common_len,
                    common_len,
                );
            }
        } else {
            // First request: create and store the context
            let ctx = make_context(loaded)?;
            loaded.persistent_kv = Some(PersistentKvState {
                ctx,
                cached_tokens: Vec::new(),
            });
        }

        // Decode the incremental portion of the prompt (tokens after the common prefix)
        let incremental = &tokens[common_len..];
        kv_reuse_skipped = common_len as u32;
        if !incremental.is_empty() {
            if let Some(ref state) = loaded.prefetch_state {
                state.prefetch_all_nvme();
            }
            let kv = loaded.persistent_kv.as_mut().unwrap();
            let batch_size = config.n_batch as usize;
            for chunk in incremental.chunks(batch_size) {
                kv.ctx.decode(chunk)?;
            }
            kv.cached_tokens.extend_from_slice(incremental);
        }
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

        // Always log KV reuse status so benchmark scripts and serve logs
        // can confirm the feature is active and measure per-turn savings.
        tracing::info!(
            "KV reuse [serve]: turn skipped={} / total={} prompt tokens; \
             incremental prefill {} tokens in {:.1} ms ({})",
            kv_reuse_skipped,
            prompt_len,
            incremental.len(),
            prompt_ms,
            if kv_reuse_skipped > 0 { "WARM" } else { "COLD" },
        );

        // Temporarily take the context out to run generation, then return it.
        // We can't hold `loaded.persistent_kv` as a borrow while also mutably
        // borrowing `loaded` for prefetch/model access, so we swap it out.
        let kv_state = loaded.persistent_kv.take().unwrap();
        (kv_state.ctx, prompt_ms)
    } else {
        // Original path: fresh context per request.
        let mut ctx = make_context(loaded)?;

        // Prefetch NVMe layers before prompt eval
        if let Some(ref state) = loaded.prefetch_state {
            state.prefetch_all_nvme();
        }

        let batch_size = config.n_batch as usize;
        for chunk in tokens.chunks(batch_size) {
            ctx.decode(chunk)?;
        }
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        (ctx, prompt_ms)
    };

    // Generation loop
    let mut generated_text = String::new();
    let mut n_generated: u32 = 0;
    let gen_start = Instant::now();

    for _ in 0..sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = loaded.model.is_eog(token_id);
        let piece = loaded.model.token_to_piece(token_id);

        n_generated += 1;
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        if token_tx
            .send(GeneratedToken {
                text: piece,
                token_id,
                tok_per_sec,
                is_eog,
            })
            .is_err()
        {
            break;
        }

        if is_eog {
            break;
        }

        if !loaded.keep_resident {
            if let Some(ref state) = loaded.prefetch_state {
                state.prefetch_all_nvme();
            }
        }

        ctx.decode(&[token_id])?;

        // Track generated token IDs for KV reuse: the decode above extended the
        // KV with this token, so we append it to cached_tokens so the next
        // request can find a match including the full response.
        if kv_reuse {
            if let Some(ref mut kv) = loaded.persistent_kv {
                kv.cached_tokens.push(token_id);
            }
        }
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    // Return the context to persistent_kv for the next request.  The context
    // was swapped out of persistent_kv before generation; restore it now so it
    // survives to the next call.  The cached_tokens accumulated the prompt AND
    // the generated response during the loop above (via the in-loop push); the
    // `tokens` vec (prompt only) becomes the new base if persistent_kv was None.
    if kv_reuse {
        let cached = loaded
            .persistent_kv
            .take()
            .map(|kv| kv.cached_tokens)
            .unwrap_or_else(|| tokens.clone());
        loaded.persistent_kv = Some(PersistentKvState {
            ctx,
            cached_tokens: cached,
        });
        tracing::debug!(
            "KV reuse: cached {} tokens for next request",
            loaded.persistent_kv.as_ref().map_or(0, |kv| kv.cached_len()),
        );
    }

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
        streaming: None,
        time_to_first_token_ms: 0.0,
        tok_per_sec_steady: avg_tps,
        warmup_tokens: 0,
        decode_token_ms: Vec::new(),
        prefill_batch_ms: Vec::new(),
        tok_per_sec_prefill_steady: 0.0,
        kv_reuse_skipped_tokens: kv_reuse_skipped,
    })
}

/// Compute GPU budget for model weights (bytes) after reserving space for
/// KV cache and compute buffers within the Metal working set.
pub fn compute_gpu_budget(hw: &HardwareProfile, metadata: &ModelMetadata, context_length: u32) -> u64 {
    let gpu_working_set = hw.gpu.as_ref().map_or(0, |g| g.vram_bytes);
    // KV cache on GPU: 2 * layers * kv_heads * head_dim * 2 bytes * context
    let head_dim = if metadata.num_heads > 0 {
        metadata.embedding_dim as u64 / metadata.num_heads as u64
    } else {
        0
    };
    let kv_on_gpu = 2 * metadata.num_layers as u64
        * metadata.num_kv_heads as u64
        * head_dim
        * 2
        * context_length as u64;
    // Reserve runtime overhead for compute buffers + framework. Metal needs
    // ~2 GiB headroom on Apple Silicon; Intel SYCL on Arrow Lake is leaner
    // (~512 MiB compute buffer observed on Gemma 3 1B).
    let runtime_overhead: u64 = if cfg!(target_os = "macos") {
        2 * (1 << 30)
    } else {
        1 << 30
    };
    gpu_working_set
        .saturating_sub(kv_on_gpu)
        .saturating_sub(runtime_overhead)
}

/// Derive `n_gpu_layers` from a PlacementPlan.
///
/// In expert-streaming mode, expert tensors are on the Hypura NVMe buffer (not Metal),
/// so they don't count against GPU working set or the NVMe-layer cutoff. All layers
/// can be offloaded to Metal — the eval_callback loads expert data on demand.
///
/// In other modes, caps at the minimum of:
/// 1. The first NVMe layer (layers with NVMe tensors must stay on CPU)
/// 2. The GPU working set capacity
pub fn gpu_layers_from_placement(
    plan: &PlacementPlan,
    gguf: &GgufFile,
    gpu_budget_bytes: u64,
) -> i32 {
    // SparseMoeMmap: if model fits in GPU, offload all layers. If not, use CPU-only
    // (ngl=0) and rely on mmap + OS page cache for the sparse active working set.
    if plan.inference_mode == InferenceMode::SparseMoeMmap {
        let total_bytes = gguf.total_tensor_bytes();
        if total_bytes <= gpu_budget_bytes {
            let max_layer = gguf.tensors.iter().filter_map(|t| t.layer_index).max().unwrap_or(0);
            return max_layer as i32 + 1 + 1; // all layers + output
        } else {
            tracing::info!(
                "Sparse MoE mmap: model ({:.1} GB) exceeds GPU budget ({:.1} GB), using CPU-only (ngl=0)",
                total_bytes as f64 / (1u64 << 30) as f64,
                gpu_budget_bytes as f64 / (1u64 << 30) as f64,
            );
            return 0;
        }
    }

    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let mut max_layer: i32 = -1;
    let mut first_nvme_layer: Option<u32> = None;

    // Compute per-layer sizes (excluding streamed tensors from GPU budget)
    let mut layer_sizes: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();

    for t in &gguf.tensors {
        if let Some(layer_idx) = t.layer_index {
            max_layer = max_layer.max(layer_idx as i32);

            // In streaming modes, NVMe-streamed tensors go to the Hypura pool buffer,
            // not Metal shared buffers — don't count them for GPU budget/NVMe cutoff.
            if expert_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(role, TensorRole::MoeFusedExperts) {
                    continue;
                }
            }
            if dense_ffn_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(role, TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown) {
                    continue;
                }
            }

            *layer_sizes.entry(layer_idx).or_default() += t.size_bytes;
            if plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme) {
                first_nvme_layer = Some(match first_nvme_layer {
                    Some(existing) => existing.min(layer_idx),
                    None => layer_idx,
                });
            }
        }
    }

    if max_layer < 0 {
        return 0;
    }

    // Cap by NVMe cutoff (in expert-streaming, first_nvme_layer is None → no cap)
    let from_nvme = match first_nvme_layer {
        Some(nvme_start) => nvme_start as i32 + 1,
        None => max_layer + 1 + 1,
    };

    // Cap by GPU working set: sum layers until budget exhausted.
    let non_layer_gpu_size: u64 = gguf
        .tensors
        .iter()
        .filter(|t| t.layer_index.is_none())
        .map(|t| t.size_bytes)
        .sum();
    let mut cumulative: u64 = non_layer_gpu_size;
    let mut max_fitting: i32 = 0;
    for (&layer_idx, &size) in &layer_sizes {
        cumulative += size;
        if cumulative <= gpu_budget_bytes {
            max_fitting = layer_idx as i32 + 1;
        } else {
            break;
        }
    }
    // +1 for the output layer llama.cpp counts separately
    let from_capacity = max_fitting + 1;

    from_nvme.min(from_capacity)
}

/// Run inference on a blocking thread. Streams tokens via `token_tx`.
pub fn generate_blocking(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
    let mut ctx = LlamaContext::new(&model, config.n_ctx, config.n_batch, config.n_threads)?;
    let mut sampler = LlamaSampler::new(&config.sampling);

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Process prompt
    let prompt_start = Instant::now();
    // Decode in batches if prompt is longer than n_batch
    let batch_size = config.n_batch as usize;
    for chunk in tokens.chunks(batch_size) {
        ctx.decode(chunk)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

    // Generation loop
    let mut generated_text = String::new();
    let mut n_generated: u32 = 0;
    let gen_start = Instant::now();

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let piece = model.token_to_piece(token_id);

        n_generated += 1;
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        let gen_token = GeneratedToken {
            text: piece,
            token_id,
            tok_per_sec,
            is_eog,
        };

        if token_tx.send(gen_token).is_err() {
            break;
        }

        if is_eog {
            break;
        }

        ctx.decode(&[token_id])?;
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
        streaming: None,
        time_to_first_token_ms: 0.0,
        tok_per_sec_steady: avg_tps,
        warmup_tokens: 0,
        decode_token_ms: Vec::new(),
        prefill_batch_ms: Vec::new(),
        tok_per_sec_prefill_steady: 0.0,
        kv_reuse_skipped_tokens: 0,
    })
}

/// Run inference with NVMe-aware tensor scheduling.
/// Uses custom buffer type for NVMe-tier tensors + cb_eval for layer tracking.
pub fn generate_with_nvme_scheduling(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    // Check if there are any NVMe tensors
    let has_nvme = plan
        .tier_assignments
        .values()
        .any(|t| *t == StorageTier::Nvme);

    if !has_nvme {
        return generate_blocking(model_path, prompt, config, n_gpu_layers, token_tx, telemetry);
    }

    // Create custom buffer type for NVMe-tier tensors
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    // Expert/dense-FFN streaming: use_mmap=false so Metal creates individual GPU buffers
    // for resident tensors instead of one giant MTLBuffer for the entire model file.
    let use_mmap = !matches!(
        plan.inference_mode,
        InferenceMode::ExpertStreaming | InferenceMode::DenseFfnStreaming
    );

    // Dense FFN streaming: redirect FFN tensor fread to a small scratch buffer during
    // model loading. Without this, fread commits ~22 GB of anonymous mmap pages for
    // FFN tensors, causing OOM on 32 GB machines.
    if plan.inference_mode == InferenceMode::DenseFfnStreaming {
        controller.enable_dense_ffn_scratch(gguf);
    }

    let model = LlamaModel::load_with_overrides(
        model_path,
        n_gpu_layers,
        use_mmap,
        overrides.as_ptr(),
    )?;

    // Build prefetch state with layer groupings and file offsets
    let num_layers = model.n_layers() as u32;

    // Determine which layers are NVMe (released after use) vs RAM (loaded once, kept)
    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine if NVMe layers can stay resident in physical memory.
    // When the NVMe spill is modest relative to total RAM, we keep NVMe-tier data
    // loaded after the first forward pass — eliminating all NVMe I/O for subsequent
    // tokens. This is the key optimization for "barely overflows" models like
    // Mixtral 30.9GB on 32GB: the 2GB NVMe spill stays resident, so only the first
    // forward pass incurs NVMe I/O.
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();
    // Keep-resident mode: keep NVMe data loaded after the first forward pass,
    // eliminating all NVMe I/O for subsequent tokens.
    //
    // Estimate actual committed memory: GPU layers via mmap commit ~60% of their
    // size on Apple Silicon (demand paging), our buffer commits its full allocation,
    // plus ~2.5 GB for KV cache + Metal overhead.
    //
    // Keep-resident when: estimated_committed + nvme_bytes fits in RAM with 4 GB
    // headroom for page cache. This lets small-spill models (Mixtral 2 GB on 32 GB)
    // stay resident while large-spill models (Llama 70B, 16 GB NVMe) use streaming.
    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100; // ~60% committed via mmap
    let runtime_overhead: u64 = 5 * (1 << 29); // ~2.5 GB for KV cache + Metal
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30); // 4 GB for page cache + system

    let keep_resident = nvme_bytes > 0
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(headroom);

    // Preloading is separate: only preload when estimated committed memory
    // (including all buffer layers pre-loaded) fits with 6 GB headroom.
    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(6 * (1 << 30));

    if keep_resident {
        tracing::info!(
            "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
            total_ram as f64 / (1u64 << 30) as f64,
        );
    } else if nvme_bytes > 0 {
        tracing::info!(
            "NVMe streaming mode: {:.2} GB NVMe spill, est. committed {:.1} GB + {:.1} GB NVMe > {:.1} GB limit",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            estimated_committed as f64 / (1u64 << 30) as f64,
            nvme_bytes as f64 / (1u64 << 30) as f64,
            total_ram.saturating_sub(headroom) as f64 / (1u64 << 30) as f64,
        );
    }
    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let any_streaming = expert_streaming || dense_ffn_streaming;

    // Unified memory budget for pool sizing and residency decisions.
    // Streaming modes use use_mmap=false → GPU tensors 100% committed.
    let metadata_for_budget = match ModelMetadata::from_gguf(gguf) {
        Ok(m) => Some(m),
        Err(e) => {
            tracing::warn!("metadata parse failed for memory-budget sizing; falling back: {e}");
            None
        }
    };
    let head_dim = metadata_for_budget
        .as_ref()
        .map(|m| {
            if m.num_heads > 0 {
                m.embedding_dim as u64 / m.num_heads as u64
            } else {
                0
            }
        })
        .unwrap_or(0);
    let num_kv_heads = metadata_for_budget
        .as_ref()
        .map(|m| m.num_kv_heads)
        .unwrap_or(0);

    let memory_budget = MemoryBudget::compute(
        total_ram,
        gpu_bytes,
        !any_streaming, // use_mmap=false for streaming modes
        num_layers,
        num_kv_heads,
        head_dim,
        config.n_ctx,
        plan.kv_cache_plan.kv_quantization,
    );

    tracing::info!(
        "Memory budget: {:.1} GB committed ({:.1} GPU + {:.1} KV + {:.1} Metal + {:.1} OS), {:.1} GB available",
        memory_budget.total_committed as f64 / 1e9,
        memory_budget.gpu_committed as f64 / 1e9,
        memory_budget.kv_cache_bytes as f64 / 1e9,
        memory_budget.metal_overhead as f64 / 1e9,
        memory_budget.os_overhead as f64 / 1e9,
        memory_budget.available as f64 / 1e9,
    );

    if expert_streaming {
        // Expert-streaming: non-expert tensors on GPU/Metal, experts on NVMe buffer.
        let num_experts = gguf.get_u32("expert_count").unwrap_or(8);
        // Dynamic pool slots: each slot = largest fused expert tensor (~385 MB for Mixtral).
        // Min 6 (2 layers × 3 tensors), upstream cap 18 (6 layers × 3 tensors).
        //
        // Widening the cap by default backfired on Mixtral 16 GB: with 36
        // slots and a 323 MB slot size the pool eats 11.6 GB of the 12.9 GB
        // post-overhead budget, leaving < 1.5 GB for kernel page cache during
        // streaming I/O. Major page faults skyrocket and tok/s collapses.
        //
        // The upstream cap of 18 keeps ~7 GB of headroom on a 16 GB budget.
        // Users with more memory can opt-in to wider pools via
        // `HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER` (which `pool_slots` honors).
        // Setting multiplier=2.0 raises the effective cap to 36; available
        // memory is still the binding constraint via the `available /
        // slot_size` clamp.
        let expert_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| matches!(TensorRole::from_name(&t.name), TensorRole::MoeFusedExperts))
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let num_slots = memory_budget.pool_slots(expert_slot_size, 6, 18);
        let pool = controller.activate_expert_pool(gguf, num_experts, num_slots)?;
        // Clone-then-shadow so the outer-scope `memory_budget` stays
        // available for downstream code (notably the E4.2 resident-MoE
        // budget check, which needs the pre-resident `available` figure
        // alongside `pool_bytes`).
        let memory_budget = memory_budget.clone().with_pool(pool.pool_size as u64);
        tracing::info!(
            "Expert-streaming mode: {:.2} GB expert tensors on NVMe, {:.0} MB pool ({} slots), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.pool_size as f64 / 1e6,
            pool.num_slots,
            memory_budget.available as f64 / 1e9,
        );

        *prefetch_state
            .expert_pool
            .lock()
            .expect("expert_pool mutex poisoned during expert pool initialisation") =
            Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe {
            &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
        };
        state_mut.fused_tensor_ptrs = tensor_ptrs;
        // Audit Phase 2: PrefetchState captured its own copy of buffer_base
        // before pool activation. Once activate_expert_pool releases the
        // loading buffer, that pointer is stale and must be nulled too.
        // Otherwise generic submit_* paths can still issue pread() into
        // freed memory (caught by ASAN as heap-buffer-overflow).
        *prefetch_state
            .buffer_base
            .lock()
            .expect("buffer_base mutex poisoned during expert pool activation") =
            None;

        prefetch_state
            .expert_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else if dense_ffn_streaming {
        // Dense FFN-streaming: attention+norms on GPU, FFN on NVMe pool buffer.
        // Dynamic pool slots: each slot = largest FFN tensor (~193 MB for Llama 70B).
        // Min 6 (2 layers × 3 tensors), max 24 (8 layers).
        let ffn_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                matches!(
                    TensorRole::from_name(&t.name),
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                )
            })
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let num_slots = memory_budget.pool_slots(ffn_slot_size, 6, 24);
        let pool = controller.activate_dense_ffn_pool(gguf, num_slots)?;
        let _memory_budget = memory_budget.clone().with_pool(pool.pool_size as u64);
        tracing::info!(
            "Dense FFN-streaming mode: {:.2} GB FFN tensors on NVMe, {:.0} MB pool ({} slots), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.pool_size as f64 / 1e6,
            pool.num_slots,
            _memory_budget.available as f64 / 1e9,
        );

        // Prefetch lookahead = (pool_slots / 3) - 1 (reserve current layer)
        let lookahead = ((num_slots / 3).saturating_sub(1)).max(1) as u32;
        *prefetch_state
            .expert_pool
            .lock()
            .expect("expert_pool mutex poisoned during dense-ffn pool initialisation") =
            Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe {
            &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
        };
        state_mut.fused_tensor_ptrs = tensor_ptrs;
        state_mut.dense_ffn_lookahead = lookahead;
        *prefetch_state
            .buffer_base
            .lock()
            .expect("buffer_base mutex poisoned during dense-ffn pool activation") =
            None;

        prefetch_state
            .dense_ffn_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        prefetch_state
            .keep_nvme_resident
            .store(keep_resident, std::sync::atomic::Ordering::Relaxed);
    }

    // Start multi-threaded I/O pool (opens per-worker fd / posix_fadvise).
    // Same upstream-adaptive default + Intel-port override as the
    // start_io_pool call site in `prepare_inference` above.
    // Phase A (refcount-fix): N=1 cap for ExpertStreaming removed.
    // The ExpertPool::in_use_per_layer counter (bumped by
    // eval_callback_expert_streaming ASK=true / decremented ASK=false)
    // makes the eviction policy refuse to reuse pool slots that are
    // currently being read by ggml compute threads, eliminating the
    // NaN race that motivated the cap in commit 05385a5. The env
    // override knob HYPURA_FORCE_MULTI_WORKER stays as a kill-switch
    // (set to 0/false to force N=1 if a regression appears).
    let num_io_workers = crate::config::IntelDeviations::resolve()
        .iopool_workers
        .unwrap_or_else(|| {
            // Expert-streaming is especially sensitive to per-layer I/O stalls.
            // Use a wider default fan-out here; other modes keep the prior
            // conservative half-core heuristic.
            if expert_streaming {
                (num_performance_cores() as usize).clamp(2, 4)
            } else {
                (num_performance_cores() as usize / 2).clamp(2, 4)
            }
        });
    let force_single = std::env::var("HYPURA_FORCE_SINGLE_WORKER")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    let num_io_workers = if force_single { 1 } else { num_io_workers };
    prefetch_state.start_io_pool(num_io_workers)?;

    // Only preload when the full model fits with 6 GB headroom.
    // For "barely overflows" models (Mixtral on 32GB), skip preloading —
    // layers will be loaded lazily via ensure_layer_loaded on first use,
    // then kept resident (not released) for subsequent tokens.
    // Expert-streaming never preloads — experts are loaded on demand.
    let any_streaming = expert_streaming || dense_ffn_streaming;
    if !any_streaming && should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident && !any_streaming {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold {:.1} GB (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
            (total_ram.saturating_sub(6 * (1 << 30))) as f64 / (1u64 << 30) as f64,
        );
    }

    let nvme_tensor_count = prefetch_state.tensor_map.len();
    let nvme_layer_count = prefetch_state.layer_regions.len();
    tracing::info!(
        "Prefetch state: {nvme_tensor_count} tensors across {nvme_layer_count} layers"
    );

    // Pass PrefetchState to cb_eval callback
    let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;

    let kv_quant = plan.kv_cache_plan.kv_quantization;
    // Expert-streaming with use_mmap=false + pool buffer keeps Metal working set small
    // enough for full batch size. No n_batch reduction needed.
    let effective_batch = config.n_batch;
    let mut ctx = LlamaContext::new_with_callback_and_kv(
        &model,
        config.n_ctx,
        effective_batch,
        config.n_threads,
        Some(eval_callback),
        state_ptr,
        kv_quant,
    )?;

    let mut sampler = LlamaSampler::new(&config.sampling);

    // KV cache manager for windowed compaction (Phase 3b)
    let mut kv_manager = if plan.kv_cache_plan.warm_window_tokens > 0 {
        Some(crate::cache::kv_cache::KvCacheManager::new(
            plan.kv_cache_plan.hot_window_tokens,
        ))
    } else {
        None
    };

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Enable I/O tracing for streaming/expert-streaming diagnostics.
    if !keep_resident || any_streaming {
        prefetch_state.enable_trace();
    }

    // Hybrid residency: keep first N layers' FFN permanently in RAM.
    // Uses the unified MemoryBudget (already accounts for GPU, KV, Metal, OS, pool).
    if dense_ffn_streaming {
        let pool_size = prefetch_state
            .expert_pool
            .lock()
            .expect("expert_pool mutex poisoned during memory-budget computation")
            .as_ref()
            .map_or(0, |p| p.pool_size as u64);
        let budget = MemoryBudget::compute(
            total_ram,
            gpu_bytes,
            false, // use_mmap=false for dense FFN streaming
            num_layers,
            num_kv_heads,
            head_dim,
            config.n_ctx,
            plan.kv_cache_plan.kv_quantization,
        )
        .with_pool(pool_size);
        let resident_budget = budget.available;

        // Compute per-layer FFN size from first layer with layouts
        let per_layer_ffn: u64 = prefetch_state
            .dense_ffn_layouts
            .values()
            .next()
            .map(|layouts| layouts.iter().map(|l| l.size as u64).sum())
            .unwrap_or(0);

        if per_layer_ffn > 0 {
            let max_resident = (resident_budget / per_layer_ffn) as u32;
            // Cap conservatively: Metal needs significant headroom for compute
            // buffers, KV cache, and page cache. On 32 GB M1 Max, 10+ resident
            // layers causes memory pressure that slows Metal compute more than
            // the I/O savings. Scale with available memory.
            let num_resident = max_resident.min(num_layers / 4);
            // Only activate residency when available memory is >50% of total RAM.
            // On 32 GB M1 Max, residency causes memory pressure that slows Metal
            // compute more than the I/O savings. Needs 64 GB+ to be beneficial.
            // Residency needs abundant headroom — Metal compute buffers, KV cache,
            // and page cache all compete with resident data. On 32 GB, even 7 GB
            // of resident data causes measurable compute slowdown.
            let min_available_for_residency = total_ram * 75 / 100;
            if num_resident >= 4 && budget.available > min_available_for_residency {
                if let Some((base, size, layers, offsets)) =
                    prefetch_state.activate_resident_ffn(num_resident)
                {
                    let state_mut = unsafe {
                        &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
                    };
                    state_mut.resident_ffn_base = base;
                    state_mut.resident_ffn_size = size;
                    state_mut.resident_ffn_layers = layers;
                    state_mut.resident_ffn_offsets = offsets;
                }
            }
        }
    }

    // E4.2 Mode 1/2: resident-MoE activation. When
    // `HYPURA_MOE_RESIDENT=on` is set, allocate a non-evicting buffer
    // for as many MoE layers' expert tensors as fit in the available
    // memory budget (after pool). For each resident layer the
    // eval_callback short-circuits expert loading entirely (no pool
    // slot allocation, no pread, just a pointer rewrite). Layers not
    // covered by the resident budget continue to stream via the pool —
    // this is Mode 2 partial residency.
    //
    // Mode 1 (full residency for ALL streamed layers) is the special
    // case where `resident_budget >= total_moe_bytes`; on Mixtral 8x7B
    // (~21 GB) Mode 1 has no operating window on a 30 GB box because
    // by the time the budget admits full residency the placement
    // solver picks FullResident anyway. Mode 2 is the production case.
    if expert_streaming {
        let moe_resident = std::env::var("HYPURA_MOE_RESIDENT")
            .map(|v| v == "on" || v == "1" || v == "true")
            .unwrap_or(false);
        if moe_resident {
            let moe_bytes: u64 = prefetch_state
                .expert_layouts
                .values()
                .flat_map(|layouts| layouts.iter())
                .map(|l| l.total_size as u64)
                .sum();

            // Query the pool that was activated earlier in this function
            // so we know how many bytes it has already committed. The
            // outer `memory_budget` was computed before pool activation,
            // so its `.available` field does NOT include pool bytes.
            // Without this subtraction, `auto_budget` over-estimates by
            // ~pool_size (e.g. 5.8 GB on Mixtral 16 GB), causing the
            // resident-MoE allocation to blow past HYPURA_MEMORY_BUDGET_GB
            // by that same amount (observed: 20.5 GB RSS on a 16 GB budget).
            let pool_allocated: u64 = prefetch_state
                .expert_pool
                .lock()
                .expect("expert_pool mutex poisoned during resident-MoE budget check")
                .as_ref()
                .map_or(0, |p| p.pool_size as u64);
            let post_pool_available = memory_budget.available.saturating_sub(pool_allocated);

            // Resident budget = post-pool available memory minus a
            // 1 GiB safety margin for the kernel page cache and KV
            // growth during long-context decode. The user can override
            // with `HYPURA_MOE_RESIDENT_BUDGET_GB` to constrain
            // residency below the auto-computed cap (useful for A/B
            // testing different K values for partial residency).
            let safety_margin: u64 = 1 << 30;
            let auto_budget: u64 = post_pool_available.saturating_sub(safety_margin);
            let resident_budget: u64 = std::env::var("HYPURA_MOE_RESIDENT_BUDGET_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .map(|gb| (gb * (1u64 << 30) as f64) as u64)
                .unwrap_or(auto_budget)
                .min(moe_bytes);
            let budget_source = if std::env::var("HYPURA_MOE_RESIDENT_BUDGET_GB").is_ok() {
                "HYPURA_MOE_RESIDENT_BUDGET_GB override"
            } else if pool_allocated > 0 {
                "auto (post-pool available minus 1 GB safety)"
            } else {
                "auto (available minus 1 GB safety)"
            };
            tracing::info!(
                "HYPURA_MOE_RESIDENT=on: MoE expert weight {:.1} GB, pre-pool available {:.1} GB, \
                 pool {:.1} GB, post-pool available {:.1} GB, resident budget {:.1} GB [{}]",
                moe_bytes as f64 / 1e9,
                memory_budget.available as f64 / 1e9,
                pool_allocated as f64 / 1e9,
                post_pool_available as f64 / 1e9,
                resident_budget as f64 / 1e9,
                budget_source,
            );
            if resident_budget == 0 {
                tracing::warn!(
                    "HYPURA_MOE_RESIDENT=on: resident_budget = 0 \
                     (pool + overhead consumes all of HYPURA_MEMORY_BUDGET_GB); \
                     no layers will be made resident. \
                     Increase HYPURA_MEMORY_BUDGET_GB or set HYPURA_MOE_RESIDENT_BUDGET_GB explicitly."
                );
            } else if let Some((base, size, layers, offsets)) =
                prefetch_state.activate_resident_moe_capped(resident_budget as usize)
            {
                let state_mut = unsafe {
                    &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
                };
                state_mut.resident_moe_base = base;
                state_mut.resident_moe_size = size;
                state_mut.resident_moe_layers = layers;
                state_mut.resident_moe_offsets = offsets;
                let total_moe_layers = prefetch_state.expert_layouts.len();
                tracing::info!(
                    "HYPURA_MOE_RESIDENT active: {}/{} layers resident ({:.1} GB); \
                     eval_callback will short-circuit expert loading for them",
                    state_mut.resident_moe_layers.len(),
                    total_moe_layers,
                    size as f64 / 1e9,
                );
                // Update memory_budget to reflect the resident-MoE allocation so
                // any future budget queries (KV reuse sizing, next-session placement)
                // see the full committed picture and cannot double-book this memory.
                let _memory_budget = memory_budget.clone().with_resident_moe(size as u64);
                tracing::debug!(
                    "Post-resident-MoE budget: {:.1} GB total committed, {:.1} GB available",
                    _memory_budget.total_committed as f64 / 1e9,
                    _memory_budget.available as f64 / 1e9,
                );
            }
        }
        prefetch_state.warm_cache_from_coactivation();
    } else if dense_ffn_streaming {
        // Pre-load the first streaming layers' FFN data so the initial eval_callback
        // doesn't stall. Skip resident layers (already loaded).
        let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
        for layer in first_streaming..(first_streaming + 4).min(num_layers) {
            if prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }
    } else {
        prefetch_state.prefetch_all_nvme();
    }

    if keep_resident && !any_streaming {
        // Keep-resident mode: disable the eval callback immediately. Layer data
        // is provided by llama.cpp's own mmap mechanism (use_mmap=true) — our
        // buffer's posix_memalign pages are overlaid with mmap file pages during
        // model loading. Calling pread would REPLACE these efficient file-backed
        // pages with anonymous pages, increasing memory pressure.
        //
        // The prefetch_all_nvme above still runs to ensure NVMe layers are loaded
        // via pread (those might not have mmap pages committed). The callback is
        // disabled so it won't block the forward pass.
        tracing::info!("Keep-resident mode; disabling eval callback");
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    // Process prompt. E4.0: capture per-batch wall time so we can
    // distinguish cold-cache first-batch cost from steady-state prefill
    // and measure the impact of phase-aware MoE optimisations (E4.2 /
    // E4.4) per batch.
    let prompt_start = Instant::now();
    let prompt_batch = effective_batch as usize;
    let mut prefill_batch_ms: Vec<f64> =
        Vec::with_capacity((tokens.len() + prompt_batch - 1) / prompt_batch);
    for chunk in tokens.chunks(prompt_batch) {
        let batch_start = Instant::now();
        ctx.decode(chunk)?;
        prefill_batch_ms.push(batch_start.elapsed().as_secs_f64() * 1000.0);
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
    // Steady-state prefill tok/s = (tokens from batch 2 onwards) /
    // (sum of batch_ms from batch 2 onwards). Drops the first batch
    // which is dominated by cold I/O (typical: 5-10x slower than
    // page-cache-hit batches that follow).
    let prefill_tok_per_sec_steady: f64 = if prefill_batch_ms.len() > 1 {
        let first_chunk = tokens.chunks(prompt_batch).next().map_or(0, |c| c.len());
        let remaining_tokens = tokens.len().saturating_sub(first_chunk) as f64;
        let remaining_ms: f64 = prefill_batch_ms[1..].iter().sum();
        if remaining_ms > 0.0 {
            remaining_tokens / (remaining_ms / 1000.0)
        } else {
            0.0
        }
    } else if prompt_ms > 0.0 {
        tokens.len() as f64 / (prompt_ms / 1000.0)
    } else {
        0.0
    };

    // Set KV cache manager position after prompt processing
    if let Some(ref mut kv_mgr) = kv_manager {
        kv_mgr.set_position(prompt_len);
    }

    // Generation loop with active prefetch/release.
    // `per_token_ms` captures the wall-clock cost of producing each
    // generated token (sample + decode + everything else in the loop
    // body except the final emit). Used by the bench harness to
    // report time-to-first-token and steady-state decode tok/s
    // (post-warmup) separately from the aggregate average — critical
    // for long-context measurements where first-token cold start
    // amortises but is still useful to see.
    let mut generated_text = String::new();
    let mut n_generated: u32 = 0;
    let gen_start = Instant::now();
    let mut per_token_ms: Vec<f64> = Vec::with_capacity(config.sampling.max_tokens as usize);
    let mut token_iter_start = gen_start;

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let piece = model.token_to_piece(token_id);

        n_generated += 1;
        generated_text.push_str(&piece);
        per_token_ms.push(token_iter_start.elapsed().as_secs_f64() * 1000.0);
        token_iter_start = Instant::now();

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        if token_tx
            .send(GeneratedToken {
                text: piece,
                token_id,
                tok_per_sec,
                is_eog,
            })
            .is_err()
        {
            break;
        }

        // `HYPURA_IGNORE_EOG=1` overrides natural completion to force
        // `--max-tokens` to actually generate that many tokens. Used by
        // the long-context bench protocol so a self-terminating prompt
        // does not give an artificially short decode-time sample. The
        // emitted tokens after EOS are not meaningful as text — they
        // are perf samples only.
        let ignore_eog = std::env::var("HYPURA_IGNORE_EOG")
            .map(|v| v == "1" || v == "true" || v == "on")
            .unwrap_or(false);
        if is_eog && !ignore_eog {
            break;
        }

        // KV cache compaction for long-context inference
        if let Some(ref mut kv_mgr) = kv_manager {
            kv_mgr.advance(&ctx);
        }

        // In standard streaming mode, request NVMe layers before next forward pass.
        // Keep-resident and expert-streaming modes don't need this — keep-resident
        // has all data loaded, expert-streaming loads experts via eval_callback.
        if !keep_resident && !any_streaming {
            prefetch_state.prefetch_all_nvme();
        }

        // Dense FFN-streaming: pre-submit early STREAMING layer prefetches before the
        // next forward pass. At the token boundary, the I/O pipe goes idle. Priming
        // the first streaming layers keeps the pipe busy through the sampling gap.
        // Resident layers are skipped (always ready).
        if dense_ffn_streaming {
            let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
            let status = prefetch_state
                .layer_status
                .lock()
                .expect("layer_status mutex poisoned during dense-ffn prefetch sweep");
            let mut to_prefetch = Vec::new();
            for layer in first_streaming..(first_streaming + 4).min(num_layers) {
                if !prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                    continue;
                }
                let s = status.get(&layer).copied();
                if s != Some(LayerStatus::Loaded) && s != Some(LayerStatus::Loading) {
                    to_prefetch.push(layer);
                }
            }
            drop(status);
            for layer in to_prefetch {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }

        let decode_start = std::time::Instant::now();
        ctx.decode(&[token_id])?;
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        prefetch_state.record_decode(decode_ms);
    }

    // Print I/O trace summary (streaming mode only)
    prefetch_state.print_trace_summary();

    // P3-D2 follow-up (D3.5): persist co-activation matrix to disk so
    // the next invocation can warm-cache via
    // `warm_cache_from_coactivation` and avoid the ~2 s cold-start
    // stall observed in P2-D2 Mixtral baselines.
    prefetch_state.persist_coactivation();

    // Snapshot counters *before* stop_io_pool drops the IoPool — once
    // dropped, snapshot() returns None.
    let streaming_snapshot = prefetch_state.streaming_summary();
    let snapshot_avg_tps = {
        let elapsed = gen_start.elapsed().as_secs_f64();
        if elapsed > 0.0 { n_generated as f64 / elapsed } else { 0.0 }
    };

    // Step 9 telemetry feedback: persist the run's measured neuron-cache
    // hit rate to ~/.hypura/runtime_stats/<model>.json so the NEXT
    // session's placement solver uses the real number instead of the
    // 0.965 PowerInfer-2 constant. Only persist when we actually ran
    // an MoE expert-streaming workload (streaming snapshot present and
    // hit rate plausibly measured — i.e. some cache traffic occurred).
    if let Some(ref snap) = streaming_snapshot {
        // pool_hit_rate is the NeuronCache hit rate (overlayed in
        // PrefetchState::streaming_summary). Persist only when at least
        // some cache traffic happened — otherwise the 0.0 rate would
        // poison the next session's placement decision.
        let has_cache_traffic =
            snap.pool_admissions > 0 || snap.pool_evictions > 0;
        if has_cache_traffic {
            let per_layer: std::collections::HashMap<u32, crate::telemetry::runtime_stats::PerLayerStats> =
                snap.per_layer_hits_misses
                    .iter()
                    .map(|(&l, &(h, m))| {
                        (l, crate::telemetry::runtime_stats::PerLayerStats { hits: h, misses: m })
                    })
                    .collect();
            let pool_bytes = prefetch_state
                .expert_pool
                .lock()
                .ok()
                .and_then(|p| p.as_ref().map(|x| x.pool_size as u64))
                .unwrap_or(0);
            let pool_slots = prefetch_state
                .expert_pool
                .lock()
                .ok()
                .and_then(|p| p.as_ref().map(|x| x.num_slots as u32))
                .unwrap_or(0);
            let stats = crate::telemetry::runtime_stats::RuntimeStats {
                moe_cache_hit_rate: snap.pool_hit_rate,
                pool_admissions: snap.pool_admissions,
                pool_evictions: snap.pool_evictions,
                tok_per_sec: snapshot_avg_tps,
                timestamp_secs: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                per_layer,
                prompt_tokens: prompt_len,
                generated_tokens: n_generated,
                memory_budget_bytes: total_ram,
                pool_bytes,
                pool_slots,
            };
            crate::telemetry::runtime_stats::save(model_path, &stats);
        }
    }

    // Emergency snapshot to phase8_logs/_emergency_streaming.json so the
    // counters survive teardown crashes (e.g. the §5.2-style segfault
    // we hit on Mixtral ExpertStreaming in P2-D2). Write happens before
    // the C++ destructor cascade; bench.rs writes the full ledger entry
    // if we make it back, but if not, this preserves the diagnosis data.
    if let Some(ref s) = streaming_snapshot {
        let payload = serde_json::json!({
            "tok_per_sec": snapshot_avg_tps,
            "tokens_generated": n_generated,
            "prompt_eval_ms": prompt_ms,
            "streaming": s,
        });
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            if let Err(e) = std::fs::create_dir_all("phase8_logs") {
                tracing::warn!("failed to create phase8_logs for emergency snapshot: {e}");
            }
            if let Err(e) = std::fs::write("phase8_logs/_emergency_streaming.json", &json) {
                tracing::warn!("failed to write emergency snapshot: {e}");
            }
            // If a label is set, also drop a per-run copy so the matrix
            // doesn't lose data when teardown crashes.
            if let Ok(label) = std::env::var("HYPURA_PHASE8_LABEL") {
                let path = format!("phase8_logs/{label}.emergency.json");
                if let Some(parent) = std::path::Path::new(&path).parent() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        tracing::warn!(
                            "failed to create emergency snapshot parent directory {}: {e}",
                            parent.display()
                        );
                    }
                }
                if let Err(e) = std::fs::write(&path, &json) {
                    tracing::warn!("failed to write labelled emergency snapshot {path}: {e}");
                }
            }
            tracing::info!(
                "emergency streaming snapshot written: phase8_logs/_emergency_streaming.json"
            );
        }
    }

    // Step 3 fix: capture perf stats and drop `ctx` BEFORE stopping the
    // IoPool. `LlamaContext::drop` calls `llama_synchronize`, which may
    // run residual eval_callback work; if the IoPool is already gone,
    // any submit_layer_load on that path would enter ensure_layer_loaded
    // and hang on the layer_notify condvar (no worker exists to flip
    // LayerStatus::Loaded). Explicit drop here keeps the destructor
    // order deterministic and matches the LoadedModel pattern.
    let perf = ctx.perf();
    drop(ctx);
    drop(sampler);

    // Stop I/O pool and clean up
    prefetch_state.stop_io_pool();

    // Clean up the Arc we leaked into the callback
    unsafe {
        Arc::from_raw(state_ptr as *const PrefetchState);
    }

    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    // Steady-state tok/s: drop the first `warmup_tokens` from
    // `per_token_ms` and average the rest. The warmup count comes from
    // `HYPURA_WARMUP_TOKENS` (default 32); long runs amortise the
    // cold-start cost out, but reporting both is the only honest way
    // to tell the bench harness which number to compare against.
    let warmup: u32 = std::env::var("HYPURA_WARMUP_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(32);
    let ttft_ms = per_token_ms.first().copied().unwrap_or(0.0);
    let steady_tps = if (per_token_ms.len() as u32) > warmup && warmup > 0 {
        let tail = &per_token_ms[warmup as usize..];
        let sum_ms: f64 = tail.iter().sum();
        if sum_ms > 0.0 {
            (tail.len() as f64) / (sum_ms / 1000.0)
        } else {
            0.0
        }
    } else if !per_token_ms.is_empty() && per_token_ms.iter().sum::<f64>() > 0.0 {
        // Run too short for warmup-discard; fall back to plain average.
        avg_tps
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
        streaming: streaming_snapshot,
        time_to_first_token_ms: ttft_ms,
        tok_per_sec_steady: steady_tps,
        warmup_tokens: warmup,
        decode_token_ms: per_token_ms,
        prefill_batch_ms,
        tok_per_sec_prefill_steady: prefill_tok_per_sec_steady,
        kv_reuse_skipped_tokens: 0,
    })
}

/// Phase B1 (pretouch): hint the kernel to readahead the model file
/// into the page cache. Reduces first-token cold-start latency for
/// FullResident and SparseMoeMmap modes by ~20% (measured on Gemma 4
/// in §14.6). Async — returns immediately, kernel populates the page
/// cache in the background. Silent on failure (perf hint only).
fn pretouch_file(path: &Path) {
    use std::os::unix::io::AsRawFd;
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return,
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return;
    }
    let fd = file.as_raw_fd();
    #[cfg(not(target_os = "macos"))]
    unsafe {
        libc::posix_fadvise(fd, 0, len as i64, libc::POSIX_FADV_WILLNEED);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        let radvisory = libc::radvisory {
            ra_offset: 0,
            ra_count: len.min(i32::MAX as u64) as i32,
        };
        libc::fcntl(fd, libc::F_RDADVISE, &radvisory);
    }
    tracing::info!(
        "pretouch: hinted {} ({:.1} GB) into page cache",
        path.display(),
        len as f64 / (1u64 << 30) as f64,
    );
}

/// Query total physical RAM. macOS uses sysctl; Linux uses sysinfo crate.
/// Resolve the runtime memory budget. Respects `HYPURA_MEMORY_BUDGET_GB`
/// (via `IntelDeviations::resolve()`) — without this cap the runtime
/// `MemoryBudget::compute` sizes the expert pool against the full real
/// RAM (e.g. 30 GB) even when the placement solver was told to plan
/// for a smaller box (e.g. 16 GB), which led to dramatic over-allocation
/// of pool slots that then forced kernel paging during streaming.
/// Returns the smaller of the platform total RAM and the deviation cap.
fn total_physical_memory() -> u64 {
    let raw = total_physical_memory_raw();
    match crate::config::IntelDeviations::resolve().memory_budget_bytes {
        Some(cap) => raw.min(cap),
        None => raw,
    }
}

#[cfg(target_os = "macos")]
fn total_physical_memory_raw() -> u64 {
    unsafe {
        let mut size: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        libc::sysctlbyname(
            name.as_ptr() as *const i8,
            &mut size as *mut u64 as *mut libc::c_void,
            &mut len as *mut usize,
            std::ptr::null_mut(),
            0,
        );
        if size == 0 { 32 * (1 << 30) } else { size }
    }
}

#[cfg(not(target_os = "macos"))]
fn total_physical_memory_raw() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let bytes = sys.total_memory();
    if bytes == 0 { 32 * (1 << 30) } else { bytes }
}

fn num_performance_cores() -> i32 {
    // macOS exposes the P-core count via sysctl; Linux uses the hybrid
    // P/E split detected from /sys/devices/cpu_core. Falls back to half
    // of logical cores when neither source is available.
    #[cfg(target_os = "macos")]
    {
        crate::profiler::cpu::sysctl_u32("hw.perflevel0.logicalcpu")
            .map(|n| n as i32)
            .unwrap_or_else(|_| {
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).max(1) as i32)
                    .unwrap_or(4)
            })
    }
    #[cfg(not(target_os = "macos"))]
    {
        // profile_cpu's hybrid detection is the source of truth on Linux.
        crate::profiler::cpu::profile_cpu()
            .map(|cpu| cpu.cores_performance as i32)
            .unwrap_or_else(|_| {
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).max(1) as i32)
                    .unwrap_or(4)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::model::gguf::{GgmlType, TensorInfo};

    fn make_gguf(layers: u32, tensors_per_layer: u32) -> GgufFile {
        let mut tensors = Vec::new();
        for l in 0..layers {
            for i in 0..tensors_per_layer {
                let name = format!("blk.{l}.tensor_{i}.weight");
                tensors.push(TensorInfo {
                    name,
                    dimensions: vec![4096, 4096],
                    dtype: GgmlType::Q4K,
                    offset: 0,
                    size_bytes: 1 << 26,
                    layer_index: Some(l),
                });
            }
        }
        GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 0,
        }
    }

    fn make_plan(assignments: HashMap<String, StorageTier>) -> PlacementPlan {
        PlacementPlan {
            model_id: "test".into(),
            hardware_profile_hash: "".into(),
            tier_assignments: assignments,
            prefetch_schedule: PrefetchSchedule { layer_prefetches: vec![] },
            estimated_tok_per_sec: 0.0,
            estimated_time_to_first_token: 0.0,
            kv_cache_plan: KvCachePlan {
                hot_window_tokens: 0, warm_window_tokens: 0,
                hot_tier: StorageTier::Gpu, warm_tier: StorageTier::Ram,
                hot_bytes: 0, warm_bytes: 0, kv_quantization: None,
            },
            experience_tier: ExperienceTier::Fast,
            inference_mode: InferenceMode::FullStreaming,
        }
    }

    #[test]
    fn test_gpu_layers_offloads_all() {
        // On unified memory, all layers should be GPU-offloaded
        // regardless of individual tensor tier assignments
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            assignments.insert(t.name.clone(), StorageTier::Gpu);
        }
        let plan = make_plan(assignments);
        // 10 layers (0-9) + 1 output = 11
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 11);
    }

    #[test]
    fn test_gpu_layers_mixed_tiers_stops_at_nvme() {
        // Only offload layers before the first NVMe layer
        // Layers 0-5 on GPU, layers 6-9 on NVMe
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            let tier = if t.layer_index.unwrap() < 6 {
                StorageTier::Gpu
            } else {
                StorageTier::Nvme
            };
            assignments.insert(t.name.clone(), tier);
        }
        let plan = make_plan(assignments);
        // Layers 0-5 on GPU (6 layers) + 1 output = 7
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 7);
    }

    #[test]
    fn test_gpu_layers_empty() {
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors: vec![],
            data_offset: 0,
        };
        let plan = make_plan(HashMap::new());
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 0);
    }
}
