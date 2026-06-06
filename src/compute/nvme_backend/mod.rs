// P2-C1: nvme_backend was split into submodules. `iopool` and `types`
// are clean extractions; the remaining 2,600 LOC below (PrefetchState,
// ExpertPool, HypuraBuftController, eval callbacks) share enough
// private fields that further splitting would create a worse
// public/private boundary. Deferred to a follow-up phase.

mod iopool;
mod types;

pub use iopool::IoPool;
pub use types::{IoTrace, LayerStatus, PrefetchRequest, TensorLocation, TraceEvent};

pub(crate) use iopool::{IoCompletion, IoInFlight, IoPoolTask};

/// Phase 2 (#5) F2 — merge contiguous pread regions into larger
/// blocks before submission, to amortise per-pread overhead. A new
/// task is started when:
///   (a) the next region's file_offset != prev's file_offset + size
///       (non-contiguous; can't combine into one pread), OR
///   (b) the running merged size has reached `min_block`.
///
/// Each task's inner Vec is a single contiguous run that the worker
/// will pread sequentially. Returns the new partition; the order of
/// regions within a task is preserved.
fn coalesce_regions(
    tasks: Vec<Vec<(usize, usize, u64)>>,
    min_block: usize,
) -> Vec<Vec<(usize, usize, u64)>> {
    // Flatten all incoming regions first (we lose the original
    // task boundaries; they were just chunking-for-workers, and the
    // coalesce step does its own chunking).
    let mut flat: Vec<(usize, usize, u64)> = tasks.into_iter().flatten().collect();
    if flat.is_empty() {
        return Vec::new();
    }
    // Sort by file offset for deterministic contiguity detection.
    flat.sort_by_key(|&(_, _, file_offset)| file_offset);

    let mut out: Vec<Vec<(usize, usize, u64)>> = Vec::new();
    let mut current: Vec<(usize, usize, u64)> = Vec::new();
    let mut current_bytes: usize = 0;
    let mut last_end: Option<u64> = None;

    for (offset, size, file_offset) in flat {
        let is_contiguous = matches!(last_end, Some(end) if end == file_offset);
        if !is_contiguous && !current.is_empty() {
            // Break: non-contiguous from previous run.
            out.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push((offset, size, file_offset));
        current_bytes += size;
        last_end = Some(file_offset + size as u64);
        if current_bytes >= min_block {
            out.push(std::mem::take(&mut current));
            current_bytes = 0;
            last_end = None;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cache::coactivation::CoActivationMatrix;
use crate::cache::neuron_cache::NeuronCache;
use crate::io::expert_layout::{ExpertLayout, ExpertTensorType};
use crate::model::gguf::GgufFile;
use crate::model::tensor_role::TensorRole;
use crate::scheduler::types::*;

fn lock_or_recover<'a, T>(mutex: &'a Mutex<T>, name: &str) -> std::sync::MutexGuard<'a, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::error!("Mutex poisoned: {name}; recovering poisoned state");
            poisoned.into_inner()
        }
    }
}



/// Shared state between the eval callback and the inference engine.
/// This struct is passed as `user_data` to `cb_eval`.
pub struct PrefetchState {
    pub current_layer: AtomicI32,
    /// Phase 6 (replaces Phase A in_use_per_layer): the layer that
    /// was the active compute frontier immediately before
    /// `current_layer`. Eviction policy refuses to evict
    /// `prev_active_layer` because its tensor data may still be
    /// referenced by residual / attention computations on
    /// `current_layer`. Together with `current_layer`, this
    /// protects a sliding 2-layer window from cross-token slot
    /// reuse without the per-tensor refcount overhead that Phase A
    /// introduced (which was costing 25% throughput in the
    /// callback hot path).
    pub prev_active_layer: AtomicI32,
    pub tensor_map: HashMap<String, TensorLocation>,
    pub model_path: PathBuf,
    /// Loading-buffer owner (single-owner semantics via Option::take()).
    pub buffer_base: Mutex<Option<NonNull<u8>>>,
    /// Layers grouped by index: layer_idx -> Vec<(offset_in_buffer, size, file_offset)>
    pub layer_regions: HashMap<u32, Vec<(usize, usize, u64)>>,
    /// Track layer load status for async prefetch coordination
    pub layer_status: Mutex<HashMap<u32, LayerStatus>>,
    /// Notify waiters when a layer finishes loading
    pub layer_notify: Condvar,
    /// Total number of layers
    pub num_layers: u32,
    /// Whether prefetch is enabled
    pub prefetch_enabled: AtomicBool,
    /// Multi-threaded I/O pool (replaces single prefetch thread + nvme_fd)
    pub io_pool: Mutex<Option<IoPool>>,
    /// Layer indices that are on NVMe (released after use, re-loaded as needed).
    pub nvme_layers: std::collections::HashSet<u32>,
    /// When true, NVMe layers are kept in physical memory after first load
    pub keep_nvme_resident: AtomicBool,
    /// NVMe layer indices sorted ascending for sequential prefetch ordering.
    pub sorted_nvme_layers: Vec<u32>,

    // --- Expert-level data structures ---

    /// Per-layer expert tensor layouts for fused expert tensors.
    pub expert_layouts: HashMap<u32, Vec<ExpertLayout>>,
    /// Per-layer non-expert tensor regions (norms, router weights, etc.).
    pub non_expert_regions: HashMap<u32, Vec<(usize, usize, u64)>>,

    // --- Router interception ---

    /// Per-layer expert selection from the most recent router output.
    pub selected_experts: Mutex<HashMap<u32, Vec<u32>>>,
    pub num_experts_used: u32,
    pub num_experts_total: u32,
    /// E4.4: count of tokens in the most recently observed router
    /// output (`ffn_moe_argsort` post-compute). Updated atomically by
    /// `intercept_router_output`. Read by `eval_callback_expert_streaming`
    /// to decide whether the next forward pass is a multi-token batch
    /// (prefill) so the pre-router predict-load can be skipped.
    /// Persists across forward passes; a decode call after prefill
    /// will see the prefill value until the first MoE layer of the
    /// decode call's router fires and updates it back to 1.
    pub last_router_n_tokens: AtomicU32,

    // --- Neuron cache ---

    pub neuron_cache: Mutex<NeuronCache>,
    pub debug_logged_tensors: AtomicI32,

    // --- Co-activation tracking (Phase 2) ---

    pub co_activation: Mutex<CoActivationMatrix>,
    /// Previous layer expert selections for cross-layer tracking.
    pub prev_layer_experts: Mutex<Option<(u32, Vec<u32>)>>,

    // --- I/O tracing ---

    /// Expert-streaming mode: non-expert tensors GPU-resident, experts loaded on demand.
    pub expert_streaming: AtomicBool,
    /// Dense FFN-streaming mode: attention+norms GPU-resident, FFN streamed from NVMe.
    pub dense_ffn_streaming: AtomicBool,
    /// Per-layer dense FFN tensor info for pool-based loading.
    pub dense_ffn_layouts: HashMap<u32, Vec<DenseFfnLayout>>,
    /// Prefetch lookahead depth for dense FFN streaming (scales with pool slots).
    pub dense_ffn_lookahead: u32,
    /// Pool buffer for expert-streaming (slot allocator + pool base).
    pub expert_pool: Mutex<Option<ExpertPool>>,
    /// Captured ggml_tensor* pointers for fused expert tensors (for data pointer rewriting).
    pub fused_tensor_ptrs: HashMap<String, *mut hypura_sys::ggml_tensor>,

    // --- Hybrid residency (dense FFN) ---

    /// Layers whose FFN data is permanently resident in memory (not pool-managed).
    pub resident_ffn_layers: std::collections::HashSet<u32>,
    /// Base pointer of the resident FFN buffer (separate from pool).
    pub resident_ffn_base: *mut u8,
    /// Total size of the resident FFN buffer (for munmap on drop).
    pub resident_ffn_size: usize,
    /// Per-resident-layer tensor: tensor_name → offset within resident buffer.
    pub resident_ffn_offsets: HashMap<String, usize>,

    // --- E4.2 Mode 1/2: Resident MoE (expert tensors) ---

    /// MoE layers whose expert tensors are permanently resident in
    /// memory (not pool-managed). When this set covers all streamed
    /// layers, the per-batch pool churn that bounded decode at ~1 tok/s
    /// disappears — see phase8_logs/e4_prefill/STOCK_BASELINE.md for
    /// the ceiling analysis.
    pub resident_moe_layers: std::collections::HashSet<u32>,
    /// Base pointer of the resident-MoE buffer. Allocated by
    /// `activate_resident_moe`; freed on `Drop`.
    pub resident_moe_base: *mut u8,
    /// Total bytes of the resident-MoE buffer (for munmap on drop).
    pub resident_moe_size: usize,
    /// Per-fused-tensor offset within the resident-MoE buffer.
    /// Key: fused tensor name (e.g. `blk.0.ffn_gate_exps.weight`).
    pub resident_moe_offsets: HashMap<String, usize>,

    /// When true, record timestamped I/O events for post-hoc analysis.
    pub trace_enabled: AtomicBool,
    /// Trace event log. Only populated when `trace_enabled` is true.
    pub trace: IoTrace,
}

// SAFETY: buffer_base accessed under Mutex; raw pointers managed by IoPool protocol
unsafe impl Send for PrefetchState {}
unsafe impl Sync for PrefetchState {}

impl PrefetchState {
    /// Submit a layer load to the I/O pool. Decomposes into tasks based on
    /// expert-aware loading when router selections are available.
    fn submit_layer_load(&self, layer_idx: u32) {
        let base = lock_or_recover(&self.buffer_base, "PrefetchState.buffer_base")
            .map(|p| p.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        if base.is_null() {
            return;
        }

        let maybe_experts = {
            let selected =
                lock_or_recover(&self.selected_experts, "PrefetchState.selected_experts");
            selected.get(&layer_idx).cloned()
        };
        let has_expert_layouts = self.expert_layouts.contains_key(&layer_idx);

        // Each task pairs (regions, cache_marks). For non-expert tasks
        // cache_marks is empty; for expert tasks the marks are applied
        // by the IoPool worker AFTER pread succeeds (Step 1 fix).
        let mut task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            Vec::new();

        if let (Some(ref experts), true) = (&maybe_experts, has_expert_layouts) {
            tracing::trace!(
                "Expert-aware load: layer {} experts {:?}",
                layer_idx,
                experts
            );

            // Non-expert regions as one task (no cache marks needed)
            if let Some(regions) = self.non_expert_regions.get(&layer_idx) {
                if !regions.is_empty() {
                    task_pairs.push((regions.clone(), Vec::new()));
                }
            }

            // Each fused expert tensor as a separate task. We use
            // `cache.is_loaded` under the lock to skip already-loaded
            // experts — but we DO NOT call `cache.mark_loaded` here.
            // The marker travels with the task and the worker applies it
            // post-pread. This closes the race where speculative-prefetch
            // marks were observed by ensure_experts_loaded before the data
            // was actually in memory.
            let mut cache = lock_or_recover(&self.neuron_cache, "PrefetchState.neuron_cache");
            if let Some(layouts) = self.expert_layouts.get(&layer_idx) {
                for layout in layouts {
                    let tensor_type = ExpertTensorType::from_name(&layout.tensor_name)
                        .unwrap_or(ExpertTensorType::Gate);
                    let mut regions = Vec::new();
                    let mut marks = Vec::new();
                    for &eid in experts {
                        if eid >= layout.num_experts {
                            continue;
                        }
                        if cache.is_loaded(layer_idx, eid, tensor_type) {
                            continue;
                        }
                        regions.push((
                            layout.expert_buffer_offset(eid),
                            layout.expert_stride,
                            layout.expert_file_offset(eid),
                        ));
                        marks.push((layer_idx, eid, tensor_type));
                    }
                    if !regions.is_empty() {
                        task_pairs.push((regions, marks));
                    }
                }
            }
        } else {
            // Full layer load — split regions across workers for parallel I/O.
            // Each worker reads different file offsets concurrently, which saturates
            // the NVMe controller better than a single sequential reader.
            if let Some(regions) = self.layer_regions.get(&layer_idx) {
                if !regions.is_empty() {
                    let num_workers = self
                        .io_pool
                        .lock()
                        .unwrap_or_else(|poisoned| {
                            tracing::error!(
                                "Mutex poisoned: PrefetchState.io_pool; recovering poisoned state"
                            );
                            poisoned.into_inner()
                        })
                        .as_ref()
                        .map_or(1, |p| p.num_workers().max(1));
                    let chunk_size = (regions.len() + num_workers - 1) / num_workers;
                    for chunk in regions.chunks(chunk_size) {
                        task_pairs.push((chunk.to_vec(), Vec::new()));
                    }
                }
            }
        }

        if task_pairs.is_empty() {
            // Nothing to load — mark as Loaded immediately
            let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            status.insert(layer_idx, LayerStatus::Loaded);
            self.layer_notify.notify_all();
            return;
        }

        // Phase 2 (#5) F2 block-size coalescing — when
        // HYPURA_IOPOOL_MIN_BLOCK_SIZE is set, merge contiguous regions
        // until each task hits the saturation block size (default off;
        // §5.5.1 sweep saturated at 50 MB). Reduces per-pread overhead
        // on long-prompt prefill where many small expert regions get
        // submitted.
        //
        // Cache marks travel with the merged task that covers the
        // expert region. After coalescing, we re-attach marks to the
        // task whose region range contains the original (offset, size).
        // For simplicity we collect all cache_marks into the first task
        // when coalescing is enabled — the worker will mark them on
        // completion of that task, which still happens after the data
        // is in memory.
        let min_block = crate::config::IntelDeviations::resolve()
            .iopool_min_block_size
            .unwrap_or(0);
        let task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            if min_block > 0 {
                let mut all_marks: Vec<(u32, u32, ExpertTensorType)> = Vec::new();
                let regions_only: Vec<Vec<(usize, usize, u64)>> = task_pairs
                    .into_iter()
                    .map(|(r, m)| {
                        all_marks.extend(m);
                        r
                    })
                    .collect();
                let coalesced = coalesce_regions(regions_only, min_block);
                if coalesced.is_empty() {
                    coalesced.into_iter().map(|r| (r, Vec::new())).collect()
                } else {
                    let mut out: Vec<_> =
                        coalesced.into_iter().map(|r| (r, Vec::new())).collect();
                    // Attach all marks to the last task so they get applied
                    // after every other coalesced region has completed
                    // (preserving the "all data in memory before marks" invariant
                    // is approximate here — marks fire when their carrying task
                    // completes, regardless of order across tasks. Acceptable
                    // because the caller of submit_layer_load blocks on
                    // LayerStatus::Loaded which only flips after all tasks
                    // finish via the shared completion counter).
                    if let Some(last) = out.last_mut() {
                        last.1 = all_marks;
                    }
                    out
                }
            } else {
                task_pairs
            };

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_pairs.len()),
            layer_idx,
            update_status: true,
        });

        let pool = lock_or_recover(&self.io_pool, "PrefetchState.io_pool");
        let mut submitted = false;
        if let Some(ref pool) = *pool {
            if pool.tx.is_some() {
                for (regions, marks) in task_pairs {
                    pool.submit(IoPoolTask {
                        regions,
                        base,
                        base_limit: 0, // unbounded: original model-load buffer
                        tag: "layer_buffer",
                        completion: completion.clone(),
                        cache_marks: marks,
                    });
                }
                submitted = true;
            }
        }
        if !submitted {
            // Pool is missing or stopping. Mark Loaded to keep
            // shutdown / teardown paths from deadlocking
            // (legacy shutdown-safety bandaid; see AUDIT D2/B2).
            tracing::warn!(
                "IoPool not available, cannot load layer {}; marking Loaded to avoid hang",
                layer_idx
            );
            drop(pool);
            let mut status =
                lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            status.insert(layer_idx, LayerStatus::Loaded);
            self.layer_notify.notify_all();
        }
    }

    /// Submit expert-only loads for speculative prefetch.
    ///
    /// Two modes:
    /// * Standard mode (`buffer_base` non-null): pread into the legacy
    ///   loading buffer at the layout's fixed buffer_offset. Used in
    ///   the pre-pool-activation path.
    /// * Pool mode (`buffer_base` is null, ExpertPool active): allocate
    ///   slots in the pool for the target layer, rewrite tensor->data
    ///   pointers to the slots, and pread into the slot offsets.
    ///   Without this branch, speculative prefetch in expert-streaming
    ///   was a silent no-op for Mixtral / Gemma-4-26B-A4B — the
    ///   `buffer_base.is_null() return` killed every speculative call.
    ///   Pool-mode prefetch is the highest-leverage perf fix in this
    ///   sprint (Step 2 of the plan).
    fn submit_expert_load(&self, layer_idx: u32, expert_ids: &[u32]) {
        if !self.expert_layouts.contains_key(&layer_idx) {
            return;
        }

        let base = lock_or_recover(&self.buffer_base, "PrefetchState.buffer_base")
            .map(|p| p.as_ptr())
            .unwrap_or(std::ptr::null_mut());

        if !base.is_null() {
            // Standard mode: pread into the legacy loading buffer.
            self.submit_expert_load_standard(layer_idx, expert_ids, base);
        } else {
            // Pool mode: opt-in via HYPURA_POOL_SPECULATIVE_PREFETCH.
            //
            // The naive pool-mode prefetch is currently net negative on
            // Mixtral at low memory budgets: every allocate_layer call
            // that triggers eviction must `drain_io()` (wait for all
            // in-flight pread tasks to complete) before reassigning the
            // victim slot. With speculative prefetches firing on every
            // post-compute callback (32× per token for Mixtral), the
            // subsequent synchronous load on the next layer ends up
            // blocked waiting for the speculative load to drain. The
            // result is worse end-to-end latency than leaving speculative
            // prefetch off and relying on the synchronous on-demand path.
            //
            // The proper fix is per-slot generation counters (replacing
            // drain_io with a slot-local barrier — audit recommendation
            // R2). Until that lands, default to off; users with a
            // throughput-heavy workload can re-enable for A/B.
            let enabled = std::env::var("HYPURA_POOL_SPECULATIVE_PREFETCH")
                .map(|v| v == "on" || v == "1" || v == "true")
                .unwrap_or(false);
            if enabled {
                self.submit_expert_load_pool(layer_idx, expert_ids);
            }
        }
    }

    /// Pre-pool-activation speculative prefetch (legacy buffer-based).
    fn submit_expert_load_standard(
        &self,
        layer_idx: u32,
        expert_ids: &[u32],
        base: *mut u8,
    ) {
        let mut task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            Vec::new();

        // Non-expert regions (no cache marks needed)
        if let Some(regions) = self.non_expert_regions.get(&layer_idx) {
            if !regions.is_empty() {
                task_pairs.push((regions.clone(), Vec::new()));
            }
        }

        // Expert strides — defer cache marking to worker post-pread.
        {
            let mut cache = lock_or_recover(&self.neuron_cache, "PrefetchState.neuron_cache");
            if let Some(layouts) = self.expert_layouts.get(&layer_idx) {
                for layout in layouts {
                    let tensor_type = ExpertTensorType::from_name(&layout.tensor_name)
                        .unwrap_or(ExpertTensorType::Gate);
                    let mut regions = Vec::new();
                    let mut marks = Vec::new();
                    for &eid in expert_ids {
                        if eid >= layout.num_experts {
                            continue;
                        }
                        if cache.is_loaded(layer_idx, eid, tensor_type) {
                            continue;
                        }
                        regions.push((
                            layout.expert_buffer_offset(eid),
                            layout.expert_stride,
                            layout.expert_file_offset(eid),
                        ));
                        marks.push((layer_idx, eid, tensor_type));
                    }
                    if !regions.is_empty() {
                        task_pairs.push((regions, marks));
                    }
                }
            }
        }

        if task_pairs.is_empty() {
            return;
        }

        // Expert-only loads don't update layer status
        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_pairs.len()),
            layer_idx,
            update_status: false,
        });

        let pool = lock_or_recover(&self.io_pool, "PrefetchState.io_pool");
        if let Some(ref pool) = *pool {
            if pool.tx.is_some() {
                let issued = task_pairs.len() as u64;
                pool.counters
                    .prefetch_ops_issued
                    .fetch_add(issued, std::sync::atomic::Ordering::Relaxed);
                for (regions, marks) in task_pairs {
                    pool.submit(IoPoolTask {
                        regions,
                        base,
                        base_limit: 0, // unbounded: original model-load buffer
                        tag: "layer_buffer",
                        completion: completion.clone(),
                        cache_marks: marks,
                    });
                }
            }
        }
    }

    /// Pool-mode speculative prefetch: allocate slots and pread into them.
    ///
    /// Non-blocking; flips LayerStatus to Loading then back to Loaded
    /// when all tasks complete (via update_status: true on the
    /// IoCompletion). `ensure_experts_loaded` reads the cache and the
    /// layer status to decide whether to also wait on Loaded — so the
    /// speculative path and the synchronous-on-demand path can rendez-vous
    /// without spurious wait.
    fn submit_expert_load_pool(&self, layer_idx: u32, expert_ids: &[u32]) {
        let layouts = match self.expert_layouts.get(&layer_idx) {
            Some(l) if !l.is_empty() => l,
            _ => return,
        };

        // Bail if pool isn't active.
        let (pool_base, pool_size, slot_offsets, evicted_layers) = {
            let mut pool = lock_or_recover(&self.expert_pool, "PrefetchState.expert_pool");
            let pool = match pool.as_mut() {
                Some(p) => p,
                None => return,
            };
            // Don't allocate a slot if the target layer already has one.
            // allocate_layer_with_hint returns existing offsets + empty evicted
            // list when the layer is already mapped.
            let current_layer = self.current_layer.load(Ordering::Relaxed).max(0) as u32;
            let prev_active = self.prev_active_layer.load(Ordering::Relaxed);
            let (slot_offsets, evicted) = pool.allocate_layer_with_hint(
                layer_idx,
                layouts.len(),
                current_layer,
                prev_active,
                &[],
            );
            (pool.pool_base, pool.pool_size, slot_offsets, evicted)
        };
        // Sync cache state with pool eviction reality.
        if !evicted_layers.is_empty() {
            let mut cache = lock_or_recover(&self.neuron_cache, "PrefetchState.neuron_cache");
            for el in &evicted_layers {
                cache.evict_layer(*el);
            }
        }

        // Determine which experts actually need I/O (cache miss probe).
        // Build task_pairs with cache_marks deferred to worker.
        let mut task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            Vec::new();
        {
            let mut cache = lock_or_recover(&self.neuron_cache, "PrefetchState.neuron_cache");
            for (i, layout) in layouts.iter().enumerate() {
                let tensor_type = ExpertTensorType::from_name(&layout.tensor_name)
                    .unwrap_or(ExpertTensorType::Gate);
                let mut regions = Vec::new();
                let mut marks = Vec::new();
                for &eid in expert_ids {
                    if eid >= layout.num_experts {
                        continue;
                    }
                    if cache.is_loaded(layer_idx, eid, tensor_type) {
                        continue;
                    }
                    let mapped_eid = layout
                        .expert_permutation
                        .as_ref()
                        .and_then(|p| p.get(eid as usize).copied())
                        .unwrap_or(eid);
                    let pool_dest =
                        slot_offsets[i] + (mapped_eid as usize) * layout.expert_stride;
                    regions.push((pool_dest, layout.expert_stride, layout.expert_file_offset(eid)));
                    marks.push((layer_idx, eid, tensor_type));
                }
                if !regions.is_empty() {
                    task_pairs.push((regions, marks));
                }
            }
        }

        if task_pairs.is_empty() {
            return;
        }

        // Mark LayerStatus::Loading so ensure_experts_loaded waiters
        // observe the in-flight state and don't trust a partial cache.
        // The worker flips to Loaded on completion (update_status: true).
        {
            let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            status.insert(layer_idx, LayerStatus::Loading);
        }

        // Rewrite tensor->data pointers to point into the new pool slots.
        // Compute will see these once the IoCompletion's Loaded notify
        // releases the wait in ensure_experts_loaded.
        for (i, layout) in layouts.iter().enumerate() {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_pairs.len()),
            layer_idx,
            update_status: true,
        });

        let pool_lock = lock_or_recover(&self.io_pool, "PrefetchState.io_pool");
        let mut submitted = false;
        if let Some(ref pool) = *pool_lock {
            if pool.tx.is_some() {
                let issued = task_pairs.len() as u64;
                pool.counters
                    .prefetch_ops_issued
                    .fetch_add(issued, std::sync::atomic::Ordering::Relaxed);
                for (regions, marks) in task_pairs {
                    pool.submit(IoPoolTask {
                        regions,
                        base: pool_base,
                        base_limit: pool_size,
                        tag: "expert_pooled_prefetch",
                        completion: completion.clone(),
                        cache_marks: marks,
                    });
                }
                submitted = true;
            }
        }
        if !submitted {
            // Roll back the LayerStatus we set above so ensure_experts_loaded
            // can take the synchronous load path without observing a stale
            // Loading flag.
            drop(pool_lock);
            let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            status.insert(layer_idx, LayerStatus::NotLoaded);
            self.layer_notify.notify_all();
        }
    }

    /// Ensure a layer's tensor data is loaded in physical memory.
    /// Submits to the I/O pool and waits for completion.
    pub fn ensure_layer_loaded(&self, layer_idx: u32) {
        let tracing = self.trace_enabled.load(Ordering::Relaxed);
        let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
        loop {
            match status.get(&layer_idx).copied() {
                Some(LayerStatus::Loaded) => {
                    if tracing {
                        self.trace.record(TraceEvent::LayerHit(layer_idx));
                    }
                    return;
                }
                Some(LayerStatus::Loading) => {
                    // I/O pool or another thread is loading — wait
                    let wait_start = Instant::now();
                    status = self
                        .layer_notify
                        .wait(status)
                        .unwrap_or_else(|poisoned| {
                            tracing::error!(
                                "Condvar wait poisoned: PrefetchState.layer_status; recovering"
                            );
                            poisoned.into_inner()
                        });
                    if tracing
                        && status.get(&layer_idx).copied() == Some(LayerStatus::Loaded)
                    {
                        let wait_ms = wait_start.elapsed().as_secs_f64() * 1000.0;
                        self.trace.record(TraceEvent::LayerStall {
                            layer: layer_idx,
                            wait_ms,
                        });
                    }
                }
                _ => {
                    // Not loaded — submit to I/O pool and wait
                    let wait_start = Instant::now();
                    status.insert(layer_idx, LayerStatus::Loading);
                    drop(status);

                    self.submit_layer_load(layer_idx);

                    // Wait for completion (pool workers set Loaded + notify)
                    let mut status =
                        lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
                    while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
                        status = self
                            .layer_notify
                            .wait(status)
                            .unwrap_or_else(|poisoned| {
                                tracing::error!(
                                    "Condvar wait poisoned: PrefetchState.layer_status; recovering"
                                );
                                poisoned.into_inner()
                            });
                    }
                    if tracing {
                        let wait_ms = wait_start.elapsed().as_secs_f64() * 1000.0;
                        self.trace.record(TraceEvent::LayerStall {
                            layer: layer_idx,
                            wait_ms,
                        });
                    }
                    return;
                }
            }
        }
    }

    /// Release physical pages for a layer's tensors.
    pub fn release_layer(&self, layer_idx: u32) {
        let regions = match self.layer_regions.get(&layer_idx) {
            Some(r) => r,
            None => return,
        };

        let base = lock_or_recover(&self.buffer_base, "PrefetchState.buffer_base")
            .map(|p| p.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        if base.is_null() {
            return;
        }

        for &(offset, size, _) in regions {
            let ptr = unsafe { base.add(offset) };
            unsafe {
                libc::madvise(ptr as *mut c_void, size, libc::MADV_FREE);
            }
        }

        // Invalidate neuron cache entries for this layer
        lock_or_recover(&self.neuron_cache, "PrefetchState.neuron_cache").evict_layer(layer_idx);

        lock_or_recover(&self.layer_status, "PrefetchState.layer_status")
            .insert(layer_idx, LayerStatus::NotLoaded);

        if self.trace_enabled.load(Ordering::Relaxed) {
            self.trace.record(TraceEvent::Released(layer_idx));
        }
    }

    /// Pre-load all RAM-tier layers via the I/O pool.
    pub fn preload_ram_layers(&self) {
        let ram_layers: Vec<u32> = self
            .layer_regions
            .keys()
            .filter(|l| !self.nvme_layers.contains(l))
            .copied()
            .collect();

        if ram_layers.is_empty() {
            return;
        }
        tracing::info!("Pre-loading {} RAM-tier layers", ram_layers.len());

        // Submit all layers to pool
        for &layer_idx in &ram_layers {
            self.request_prefetch(PrefetchRequest::Layer(layer_idx));
        }

        // Wait for all to complete
        for &layer_idx in &ram_layers {
            let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
                status = self
                    .layer_notify
                    .wait(status)
                    .unwrap_or_else(|poisoned| {
                        tracing::error!("Condvar wait poisoned: PrefetchState.layer_status; recovering");
                        poisoned.into_inner()
                    });
            }
        }
    }

    /// Request prefetch for all NVMe layers (sorted for sequential I/O).
    pub fn prefetch_all_nvme(&self) {
        for &layer in &self.sorted_nvme_layers {
            self.request_prefetch(PrefetchRequest::Layer(layer));
        }
    }

    /// Send a non-blocking prefetch request to the I/O pool.
    pub fn request_prefetch(&self, request: PrefetchRequest) {
        match request {
            PrefetchRequest::Layer(layer_idx) => {
                let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
                match status.get(&layer_idx).copied() {
                    Some(LayerStatus::Loaded) | Some(LayerStatus::Loading) => return,
                    _ => {}
                }
                status.insert(layer_idx, LayerStatus::Loading);
                drop(status);
                self.submit_layer_load(layer_idx);
            }
            PrefetchRequest::ExpertSlices {
                layer_idx,
                expert_ids,
            } => {
                self.submit_expert_load(layer_idx, &expert_ids);
            }
        }
    }

    /// Start the multi-threaded I/O pool.
    pub fn start_io_pool(self: &Arc<Self>, num_workers: usize) -> anyhow::Result<()> {
        let pool = IoPool::new(&self.model_path, num_workers, self.clone())?;
        // Phase 7 (valgrind fix): expose the IoPool's in_flight counter
        // to the ExpertPool's allocator so it can drain pending tasks
        // before eviction. If the ExpertPool isn't initialized yet (it
        // gets activated separately), attach happens later in
        // activate_expert_pool.
        let in_flight = pool.in_flight.clone();
        *lock_or_recover(&self.io_pool, "PrefetchState.io_pool") = Some(pool);
        let mut guard = lock_or_recover(&self.expert_pool, "PrefetchState.expert_pool");
        if let Some(ref mut ep) = *guard {
            ep.attach_io_in_flight(in_flight);
        }
        Ok(())
    }

    /// Stop the I/O pool and wait for workers to finish.
    pub fn stop_io_pool(&self) {
        // Take the pool — IoPool::drop closes channel, joins workers, closes fds
        lock_or_recover(&self.io_pool, "PrefetchState.io_pool").take();
    }

    /// Snapshot the streaming counters from the currently-running pool,
    /// merged with NeuronCache + ExpertPool totals (P3-D1.2). Returns
    /// None if no pool has been started (e.g. FullResident mode).
    /// The merged numbers are what bench writes to phase8_logs/*.json.
    pub fn streaming_summary(
        &self,
    ) -> Option<crate::telemetry::metrics::StreamingSummary> {
        let pool_guard = self.io_pool.lock().ok()?;
        let pool = pool_guard.as_ref()?;
        let mut snap = pool.counters.snapshot();

        // Overlay NeuronCache hit/miss totals — IoPool's record_pool_hit
        // path isn't called from the cache itself; the cache maintains
        // its own counts so we copy them here at snapshot time.
        if let Ok(cache) = self.neuron_cache.lock() {
            let hits = cache.hits;
            let misses = cache.misses;
            let total = (hits + misses).max(1);
            snap.pool_hit_rate = hits as f64 / total as f64;

            // Per-layer breakdown for the runtime_stats JSON sidecar
            // (roadmap3 §3 — distribution shape across layers is the
            // high-information signal beyond the aggregate mean).
            for (&l, &h) in &cache.hits_by_layer {
                let m = cache.misses_by_layer.get(&l).copied().unwrap_or(0);
                snap.per_layer_hits_misses.insert(l, (h, m));
            }
            for (&l, &m) in &cache.misses_by_layer {
                snap.per_layer_hits_misses.entry(l).or_insert((0, m));
            }
        }

        // Overlay ExpertPool admissions / evictions (P3-D1.2). Ratio
        // answers the D2 sizing-vs-policy question, see phase8_logs/README.md.
        if let Ok(pool_lock) = self.expert_pool.lock() {
            if let Some(ref ep) = *pool_lock {
                snap.pool_admissions = ep.admissions.load(Ordering::Relaxed);
                snap.pool_evictions = ep.evictions.load(Ordering::Relaxed);
            }
        }

        Some(snap)
    }

    /// Compute adaptive prefetch lookahead based on measured I/O throughput.
    fn adaptive_lookahead(&self) -> u32 {
        let pool = self.io_pool.lock().unwrap();
        let throughput = pool.as_ref().map_or(3e9, |p| {
            let t = p.throughput_bps();
            if t > 0.0 {
                t
            } else {
                3e9 // Default 3 GB/s
            }
        });
        drop(pool);

        if self.sorted_nvme_layers.is_empty() {
            return 4;
        }

        let avg_layer_bytes: u64 = self
            .sorted_nvme_layers
            .iter()
            .filter_map(|l| self.layer_regions.get(l))
            .map(|regions| regions.iter().map(|r| r.1 as u64).sum::<u64>())
            .sum::<u64>()
            .checked_div(self.sorted_nvme_layers.len() as u64)
            .unwrap_or(0);

        if avg_layer_bytes == 0 {
            return 4;
        }

        // Conservative: assume 100ms compute per layer
        let compute_time_secs = 0.1;
        let loadable_per_compute = throughput * compute_time_secs;
        let needed = (avg_layer_bytes as f64 / loadable_per_compute).ceil() as u32;
        needed.clamp(2, 8)
    }

    /// Load selected experts for a layer, blocking until complete.
    /// Uses neuron cache to skip already-loaded expert strides.
    /// In pool mode, allocates pool slots, rewrites tensor->data, and preads into pool.
    pub fn ensure_experts_loaded(&self, layer_idx: u32, expert_ids: &[u32]) {
        if expert_ids.is_empty() || !self.expert_layouts.contains_key(&layer_idx) {
            return;
        }

        let tracing_on = self.trace_enabled.load(Ordering::Relaxed);
        let use_pool = self.expert_pool.lock().unwrap().is_some();

        // Pre-flight: does anything need loading? Uses the non-counting
        // `contains` so this dispatch decision does not pollute the
        // canonical hit/miss counts that the actual load path will
        // record below. Early-exit on first miss is fine here because
        // we are NOT measuring a hit rate via this loop — we are
        // deciding whether to invoke the loader at all.
        let needs_load = {
            let cache = self.neuron_cache.lock().unwrap();
            let mut missing = false;
            if let Some(layouts) = self.expert_layouts.get(&layer_idx) {
                'outer: for &eid in expert_ids {
                    for layout in layouts {
                        let tt = ExpertTensorType::from_name(&layout.tensor_name)
                            .unwrap_or(ExpertTensorType::Gate);
                        if !cache.contains(layer_idx, eid, tt) {
                            missing = true;
                            break 'outer;
                        }
                    }
                }
            }
            missing
        };

        // Step 1 fix: in pool mode, a speculative-prefetch may have set
        // LayerStatus::Loading without the data being in memory yet. If
        // status says Loading we MUST wait for Loaded even if cache
        // probes say "all loaded" — the deferred-mark fix ensures
        // marks only fire post-pread, so a Loading status overrides any
        // cache state.
        let loading_in_flight = if use_pool {
            matches!(
                self.layer_status.lock().unwrap().get(&layer_idx).copied(),
                Some(LayerStatus::Loading)
            )
        } else {
            false
        };

        if !needs_load && !loading_in_flight {
            // Even cache hits need tensor->data rewriting in pool mode
            if use_pool {
                self.rewrite_tensor_ptrs_for_layer(layer_idx);
            }
            if tracing_on {
                self.trace.record(TraceEvent::LayerHit(layer_idx));
            }
            return;
        }

        let wait_start = Instant::now();

        if use_pool {
            if loading_in_flight && !needs_load {
                // Speculative prefetch already in flight and cache is
                // satisfied — just wait on Loaded. The worker will
                // notify on completion.
                self.rewrite_tensor_ptrs_for_layer(layer_idx);
                let mut status = self.layer_status.lock().unwrap();
                while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
                    status = self.layer_notify.wait(status).unwrap();
                }
            } else {
                // Pool mode: allocate slots, rewrite tensor->data, pread into pool
                self.load_experts_pooled(layer_idx, expert_ids);
            }
        } else {
            // Standard mode: pread into the main buffer at fixed offsets
            {
                let mut status = self.layer_status.lock().unwrap();
                status.insert(layer_idx, LayerStatus::Loading);
            }
            self.submit_expert_load_with_status(layer_idx, expert_ids);
            let mut status = self.layer_status.lock().unwrap();
            while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
                status = self.layer_notify.wait(status).unwrap();
            }
        }

        if tracing_on {
            let wait_ms = wait_start.elapsed().as_secs_f64() * 1000.0;
            self.trace
                .record(TraceEvent::LayerStall { layer: layer_idx, wait_ms });
        }
    }

    /// Pool mode: allocate slots for a layer, rewrite tensor->data, pread expert strides.
    /// Keeps one task per fused tensor so multiple IoPool workers can
    /// pread in parallel — coalescing all per-layer reads into a single
    /// task (an earlier substrate-wiring sprint attempt) serialized the
    /// 3 fused-tensor reads onto one worker and regressed Mixtral wall
    /// time from ~30s to >120s for 8 tokens. Cross-task coalescing is
    /// still available opt-in via `HYPURA_IOPOOL_MIN_BLOCK_SIZE`, which
    /// applies globally across the per-tensor task partition.
    fn load_experts_pooled(&self, layer_idx: u32, expert_ids: &[u32]) {
        let layouts = match self.expert_layouts.get(&layer_idx) {
            Some(l) => l,
            None => return,
        };

        // Allocate pool slots. Snapshot current_layer first so the
        // allocator can keep its tensor data alive. Compute a
        // co-activation-aware keep_hint listing upcoming layers we
        // want NOT to evict (Step 8). Even if predictions are weak,
        // sticking to layer_idx..layer_idx+lookahead is a strictly
        // better default than the historical "evict lowest layer index"
        // which evicts layer N immediately after compute moves to N+1.
        let current_layer = self.current_layer.load(Ordering::Relaxed).max(0) as u32;
        let prev_active = self.prev_active_layer.load(Ordering::Relaxed);
        let keep_hint: Vec<u32> = {
            // Look ahead 3 layers from the current one (matching the
            // expert-prefetch lookahead window). Lock the co-activation
            // matrix briefly to ground the hint in measured cross-layer
            // patterns when available; fall back to a simple linear
            // window otherwise.
            let mut hint = Vec::with_capacity(6);
            for offset in 1..=4 {
                let target = layer_idx.saturating_add(offset);
                if target < self.num_layers {
                    hint.push(target);
                }
            }
            hint
        };
        let alloc_t0 = std::time::Instant::now();
        let (pool_base, pool_size, slot_offsets, evicted_layers) = {
            let mut pool = self.expert_pool.lock().unwrap();
            let pool = pool.as_mut().expect("pool not initialized");
            // allocate_layer_with_hint returns the layers actually
            // evicted by this call. We previously *speculatively*
            // pre-computed `evicted_layers` from the set of candidates
            // and then evicted their NeuronCache entries before the
            // allocator ran — which de-synced cache from pool whenever
            // the allocator picked a smaller subset than our prediction.
            // The cache then reported false misses for layers whose
            // data was still resident, causing redundant preads and a
            // misleadingly low `pool_hit_rate` metric.
            let (slot_offsets, evicted) = pool.allocate_layer_with_hint(
                layer_idx,
                layouts.len(),
                current_layer,
                prev_active,
                &keep_hint,
            );
            (pool.pool_base, pool.pool_size, slot_offsets, evicted)
        };
        let alloc_ms = alloc_t0.elapsed().as_secs_f64() * 1000.0;
        if alloc_ms > 5.0 {
            // Slot allocation took non-trivial time — most likely because
            // allocate_layer_with_hint had to call drain_io().  This is the
            // dominant source of the 60% CPU trough (findings.md §20.6).
            // Fix: per-slot generation counters (audit R2).
            tracing::debug!(
                "load_experts_pooled L{}: slot alloc+eviction took {:.1} ms \
                 (drain_io stall expected; audit R2 will scope it per-slot)",
                layer_idx,
                alloc_ms
            );
        }
        if !evicted_layers.is_empty() {
            let mut cache = self.neuron_cache.lock().unwrap();
            for el in &evicted_layers {
                cache.evict_layer(*el);
            }
        }

        // Rewrite tensor->data pointers to pool slots (single critical section).
        for (i, layout) in layouts.iter().enumerate() {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }

        // Build one task per fused tensor (preserves IoPool worker
        // fan-out). Cache marks travel per-task (Step 1 fix); marking
        // happens in worker after the task's pread succeeds.
        let mut task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            Vec::new();
        {
            let mut cache = self.neuron_cache.lock().unwrap();
            for (i, layout) in layouts.iter().enumerate() {
                let tensor_type = ExpertTensorType::from_name(&layout.tensor_name)
                    .unwrap_or(ExpertTensorType::Gate);
                let mut regions = Vec::new();
                let mut marks = Vec::new();
                for &eid in expert_ids {
                    if eid >= layout.num_experts {
                        continue;
                    }
                    if cache.is_loaded(layer_idx, eid, tensor_type) {
                        continue;
                    }
                    let mapped_eid = layout
                        .expert_permutation
                        .as_ref()
                        .and_then(|p| p.get(eid as usize).copied())
                        .unwrap_or(eid);
                    let pool_dest =
                        slot_offsets[i] + (mapped_eid as usize) * layout.expert_stride;
                    regions.push((
                        pool_dest,
                        layout.expert_stride,
                        layout.expert_file_offset(eid),
                    ));
                    marks.push((layer_idx, eid, tensor_type));
                }
                if !regions.is_empty() {
                    task_pairs.push((regions, marks));
                }
            }
        }

        if task_pairs.is_empty() {
            // Either nothing requested or all cache hits. Either way,
            // we still owe a Loaded transition if status is Loading.
            let mut status = self.layer_status.lock().unwrap();
            let needs_flip =
                matches!(status.get(&layer_idx).copied(), Some(LayerStatus::Loading));
            if needs_flip {
                status.insert(layer_idx, LayerStatus::Loaded);
                self.layer_notify.notify_all();
            }
            return;
        }

        // Optional cross-task coalescing — same gating as submit_layer_load.
        let min_block = crate::config::IntelDeviations::resolve()
            .iopool_min_block_size
            .unwrap_or(0);
        let task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            if min_block > 0 {
                let mut all_marks: Vec<(u32, u32, ExpertTensorType)> = Vec::new();
                let regions_only: Vec<Vec<(usize, usize, u64)>> = task_pairs
                    .into_iter()
                    .map(|(r, m)| {
                        all_marks.extend(m);
                        r
                    })
                    .collect();
                let coalesced = coalesce_regions(regions_only, min_block);
                let mut out: Vec<_> = coalesced.into_iter().map(|r| (r, Vec::new())).collect();
                if let Some(last) = out.last_mut() {
                    last.1 = all_marks;
                }
                out
            } else {
                task_pairs
            };

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_pairs.len()),
            layer_idx,
            update_status: true,
        });

        {
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loading);
        }

        let pool_lock = self.io_pool.lock().unwrap();
        let mut submitted = false;
        if let Some(ref pool) = *pool_lock {
            if pool.tx.is_some() {
                for (regions, marks) in task_pairs {
                    pool.submit(IoPoolTask {
                        regions,
                        base: pool_base,
                        base_limit: pool_size,
                        tag: "expert_pooled",
                        completion: completion.clone(),
                        cache_marks: marks,
                    });
                }
                submitted = true;
            }
        }
        drop(pool_lock);

        if !submitted {
            // No pool — mark Loaded to avoid hanging (legacy shutdown
            // bandaid). The data is wrong but the caller doesn't deadlock.
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loaded);
            self.layer_notify.notify_all();
            return;
        }

        // Wait for I/O completion
        let io_wait_t0 = std::time::Instant::now();
        let mut status = self.layer_status.lock().unwrap();
        while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
            status = self.layer_notify.wait(status).unwrap();
        }
        let io_wait_ms = io_wait_t0.elapsed().as_secs_f64() * 1000.0;
        if io_wait_ms > 5.0 {
            tracing::debug!(
                "load_experts_pooled L{}: I/O wait {:.1} ms (pread stall; \
                 alloc+evict was {:.1} ms)",
                layer_idx,
                io_wait_ms,
                alloc_ms,
            );
        }
    }

    /// Rewrite tensor->data for a layer's fused tensors to their current pool slots.
    /// Called on neuron cache hits when pool mode is active.
    fn rewrite_tensor_ptrs_for_layer(&self, layer_idx: u32) {
        let layouts = match self.expert_layouts.get(&layer_idx) {
            Some(l) => l,
            None => return,
        };

        let pool = self.expert_pool.lock().unwrap();
        let pool = match pool.as_ref() {
            Some(p) => p,
            None => return,
        };

        let slot_offsets: Vec<usize> = match pool.layer_slots.get(&layer_idx) {
            Some(slots) => slots.iter().map(|&s| s * pool.slot_size).collect(),
            None => return,
        };

        for (i, layout) in layouts.iter().enumerate() {
            if i >= slot_offsets.len() {
                break;
            }
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool.pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }
    }

    /// Submit expert-only loads that update layer status on completion (for blocking waits).
    /// Cache marking is deferred to the worker post-pread (Step 1 fix);
    /// the previous MADV_FREE-on-eviction at submit time is dropped (the
    /// kernel reclaims under pressure anyway, and the submit-side eviction
    /// raced with pread completion).
    fn submit_expert_load_with_status(&self, layer_idx: u32, expert_ids: &[u32]) {
        if !self.expert_layouts.contains_key(&layer_idx) {
            return;
        }

        let base = self
            .buffer_base
            .lock()
            .unwrap()
            .map(|p| p.as_ptr())
            .unwrap_or(std::ptr::null_mut());
        if base.is_null() {
            return;
        }

        let mut task_pairs: Vec<(Vec<(usize, usize, u64)>, Vec<(u32, u32, ExpertTensorType)>)> =
            Vec::new();

        // Non-expert regions for this layer (no cache marks)
        if let Some(regions) = self.non_expert_regions.get(&layer_idx) {
            if !regions.is_empty() {
                task_pairs.push((regions.clone(), Vec::new()));
            }
        }

        // Expert strides — defer mark_loaded to worker post-pread.
        {
            let mut cache = self.neuron_cache.lock().unwrap();
            if let Some(layouts) = self.expert_layouts.get(&layer_idx) {
                for layout in layouts {
                    let tensor_type = ExpertTensorType::from_name(&layout.tensor_name)
                        .unwrap_or(ExpertTensorType::Gate);
                    let mut regions = Vec::new();
                    let mut marks = Vec::new();
                    for &eid in expert_ids {
                        if eid >= layout.num_experts {
                            continue;
                        }
                        if cache.is_loaded(layer_idx, eid, tensor_type) {
                            continue;
                        }
                        regions.push((
                            layout.expert_buffer_offset(eid),
                            layout.expert_stride,
                            layout.expert_file_offset(eid),
                        ));
                        marks.push((layer_idx, eid, tensor_type));
                    }
                    if !regions.is_empty() {
                        task_pairs.push((regions, marks));
                    }
                }
            }
        }

        if task_pairs.is_empty() {
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loaded);
            self.layer_notify.notify_all();
            return;
        }

        // update_status: true so completion triggers LayerStatus::Loaded + notify
        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_pairs.len()),
            layer_idx,
            update_status: true,
        });

        let pool = self.io_pool.lock().unwrap();
        let mut submitted = false;
        if let Some(ref pool) = *pool {
            if pool.tx.is_some() {
                for (regions, marks) in task_pairs {
                    pool.submit(IoPoolTask {
                        regions,
                        base,
                        base_limit: 0, // unbounded: original model-load buffer
                        tag: "layer_buffer",
                        completion: completion.clone(),
                        cache_marks: marks,
                    });
                }
                submitted = true;
            }
        }
        if !submitted {
            drop(pool);
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loaded);
            self.layer_notify.notify_all();
        }
    }

    /// Load all dense FFN tensors for a layer into pool slots, blocking until complete.
    pub fn ensure_dense_ffn_loaded(&self, layer_idx: u32) {
        let layouts = match self.dense_ffn_layouts.get(&layer_idx) {
            Some(l) if !l.is_empty() => l,
            _ => return,
        };

        let tracing_on = self.trace_enabled.load(Ordering::Relaxed);

        // Check if already loaded
        {
            let status = self.layer_status.lock().unwrap();
            if status.get(&layer_idx).copied() == Some(LayerStatus::Loaded) {
                // Already loaded — just rewrite tensor pointers
                self.rewrite_dense_ffn_ptrs(layer_idx);
                if tracing_on {
                    self.trace.record(TraceEvent::LayerHit(layer_idx));
                }
                return;
            }
        }

        let wait_start = Instant::now();

        // Allocate pool slots
        let current_layer = self.current_layer.load(Ordering::Relaxed).max(0) as u32;
        let prev_active = self.prev_active_layer.load(Ordering::Relaxed);
        let slot_offsets = {
            let mut pool = self.expert_pool.lock().unwrap();
            let pool = pool.as_mut().expect("pool not initialized");
            pool.allocate_layer(layer_idx, layouts.len(), current_layer, prev_active)
        };

        // Rewrite tensor->data pointers
        let (pool_base, pool_size) = {
            let pool = self.expert_pool.lock().unwrap();
            let p = pool.as_ref().unwrap();
            (p.pool_base, p.pool_size)
        };

        for (i, layout) in layouts.iter().enumerate() {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }

        // Build pread regions
        let mut task_regions: Vec<Vec<(usize, usize, u64)>> = Vec::new();
        for (i, layout) in layouts.iter().enumerate() {
            task_regions.push(vec![(slot_offsets[i], layout.size, layout.file_offset)]);
        }

        // Submit and wait
        {
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loading);
        }

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_regions.len()),
            layer_idx,
            update_status: true,
        });

        {
            let pool_lock = self.io_pool.lock().unwrap();
            if let Some(ref pool) = *pool_lock {
                if pool.tx.is_some() {
                    for regions in task_regions {
                        pool.submit(IoPoolTask {
                            regions,
                            base: pool_base,
                            base_limit: pool_size,
                            tag: "layer_load_simple",
                            completion: completion.clone(),
                            cache_marks: Vec::new(),
                        });
                    }
                }
            }
        }

        let mut status = self.layer_status.lock().unwrap();
        while status.get(&layer_idx).copied() != Some(LayerStatus::Loaded) {
            status = self.layer_notify.wait(status).unwrap();
        }

        if tracing_on {
            let wait_ms = wait_start.elapsed().as_secs_f64() * 1000.0;
            self.trace
                .record(TraceEvent::LayerStall { layer: layer_idx, wait_ms });
        }
    }

    /// Non-blocking prefetch of a layer's dense FFN tensors into pool slots.
    pub fn prefetch_dense_ffn(&self, layer_idx: u32) {
        let layouts = match self.dense_ffn_layouts.get(&layer_idx) {
            Some(l) if !l.is_empty() => l,
            _ => return,
        };

        let current_layer = self.current_layer.load(Ordering::Relaxed).max(0) as u32;
        let prev_active = self.prev_active_layer.load(Ordering::Relaxed);
        let slot_offsets = {
            let mut pool = self.expert_pool.lock().unwrap();
            let pool = pool.as_mut().expect("pool not initialized");
            pool.allocate_layer(layer_idx, layouts.len(), current_layer, prev_active)
        };

        let (pool_base, pool_size) = {
            let pool = self.expert_pool.lock().unwrap();
            let p = pool.as_ref().unwrap();
            (p.pool_base, p.pool_size)
        };

        // Rewrite tensor pointers for when compute reaches this layer
        for (i, layout) in layouts.iter().enumerate() {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }

        let mut task_regions: Vec<Vec<(usize, usize, u64)>> = Vec::new();
        for (i, layout) in layouts.iter().enumerate() {
            task_regions.push(vec![(slot_offsets[i], layout.size, layout.file_offset)]);
        }

        if task_regions.is_empty() {
            return;
        }

        {
            let mut status = self.layer_status.lock().unwrap();
            status.insert(layer_idx, LayerStatus::Loading);
        }

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(task_regions.len()),
            layer_idx,
            update_status: true,
        });

        let pool_lock = self.io_pool.lock().unwrap();
        let issued = task_regions.len() as u32;
        if let Some(ref pool) = *pool_lock {
            if pool.tx.is_some() {
                // Phase 1 (#4) — DenseFfnStreaming prefetch: bump
                // prefetch_ops_issued and record lookahead. `dense_ffn_lookahead`
                // is the configured stride from the active pool sizing
                // (see prepare_inference dense-ffn branch). Direct atomic
                // bump here (not via record_prefetch_token which would
                // also count toward lookahead samples — we want the
                // ops_issued bump but the lookahead sample is recorded
                // separately below with ops_issued=0 to avoid duplicate
                // counting).
                pool.counters
                    .prefetch_ops_issued
                    .fetch_add(issued as u64, std::sync::atomic::Ordering::Relaxed);
                pool.counters.record_prefetch_token(
                    self.dense_ffn_lookahead.max(1),
                    0,
                    0,
                );
                for regions in task_regions {
                    pool.submit(IoPoolTask {
                        regions,
                        base: pool_base,
                        base_limit: pool_size,
                        tag: "dense_ffn_prefetch",
                        completion: completion.clone(),
                        cache_marks: Vec::new(),
                    });
                }
            }
        }
    }

    /// Allocate a resident buffer for the first `num_layers` FFN layers and load their
    /// data from the model file. These layers' tensors point into this permanent buffer
    /// instead of the pool, eliminating all I/O during inference.
    ///
    /// SAFETY: must be called after `activate_dense_ffn_pool` and `start_io_pool`.
    /// Mutates self through unsafe cast (same pattern as expert pool activation).
    pub fn activate_resident_ffn(
        &self,
        num_resident: u32,
    ) -> Option<(
        *mut u8,
        usize,
        std::collections::HashSet<u32>,
        HashMap<String, usize>,
    )> {
        if num_resident == 0 {
            return None;
        }

        // Compute total size and build offset map
        let mut total_size: usize = 0;
        let mut offsets: HashMap<String, usize> = HashMap::new();
        let mut resident_layers = std::collections::HashSet::new();

        for layer in 0..num_resident {
            if let Some(layouts) = self.dense_ffn_layouts.get(&layer) {
                for layout in layouts {
                    offsets.insert(layout.tensor_name.clone(), total_size);
                    total_size += layout.size;
                    // Align to page boundary
                    total_size = (total_size + 4095) & !4095;
                }
                resident_layers.insert(layer);
            }
        }

        if total_size == 0 {
            return None;
        }

        // Allocate resident buffer
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            tracing::warn!(
                "Failed to allocate resident FFN buffer ({:.1} GB)",
                total_size as f64 / 1e9,
            );
            return None;
        }
        let base = base as *mut u8;

        tracing::info!(
            "Resident FFN buffer: {:.1} GB for {} layers (layers 0-{})",
            total_size as f64 / 1e9,
            num_resident,
            num_resident - 1,
        );

        // Load data via I/O pool (blocking)
        let mut all_regions: Vec<Vec<(usize, usize, u64)>> = Vec::new();
        for layer in 0..num_resident {
            if let Some(layouts) = self.dense_ffn_layouts.get(&layer) {
                for layout in layouts {
                    if let Some(&offset) = offsets.get(&layout.tensor_name) {
                        all_regions.push(vec![(offset, layout.size, layout.file_offset)]);
                    }
                }
            }
        }

        if !all_regions.is_empty() {
            let load_start = Instant::now();
            // Use a sentinel layer index for the completion tracker
            let sentinel_layer = self.num_layers + 1;
            {
                let mut status = self.layer_status.lock().unwrap();
                status.insert(sentinel_layer, LayerStatus::Loading);
            }

            let completion = Arc::new(IoCompletion {
                remaining: AtomicUsize::new(all_regions.len()),
                layer_idx: sentinel_layer,
                update_status: true,
            });

            {
                let pool_lock = self.io_pool.lock().unwrap();
                if let Some(ref pool) = *pool_lock {
                    if pool.tx.is_some() {
                        for regions in all_regions {
                            pool.submit(IoPoolTask {
                                regions,
                                base,
                                base_limit: 0,
                                tag: "all_regions_buffer",
                                completion: completion.clone(),
                                cache_marks: Vec::new(),
                            });
                        }
                    }
                }
            }

            // Wait for all I/O to complete
            let mut status = self.layer_status.lock().unwrap();
            while status.get(&sentinel_layer).copied() != Some(LayerStatus::Loaded) {
                status = self.layer_notify.wait(status).unwrap();
            }
            status.remove(&sentinel_layer);

            let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            tracing::info!(
                "Resident FFN loaded: {:.1} GB in {:.1}s ({:.1} GB/s)",
                total_size as f64 / 1e9,
                load_ms / 1000.0,
                total_size as f64 / 1e9 / (load_ms / 1000.0),
            );
        }

        // Rewrite tensor->data for resident layers
        for (name, &offset) in &offsets {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data = base.add(offset) as *mut c_void;
                    }
                }
            }
        }

        Some((base, total_size, resident_layers, offsets))
    }

    /// E4.2 Mode 1/2 — Activate MoE residency: allocate a non-evicting
    /// buffer for as many MoE layers' expert tensors as fit within
    /// `max_bytes`, load them from NVMe once, never evict. The
    /// eval_callback short-circuits expert loading for any layer in
    /// `resident_moe_layers` (rewrites tensor->data to the resident
    /// buffer, no pool churn).
    ///
    /// Layer selection: lowest layer index first. Mixtral and similar
    /// architectures have no strong reason to prefer high-index
    /// layers; index-order makes the partial residency deterministic
    /// and reproducible. A future iteration could pick the layers
    /// with highest measured hit rate from `runtime_stats` instead.
    ///
    /// `max_bytes == 0` means "no cap, take everything" (Mode 1
    /// semantics). Otherwise this is Mode 2 partial residency.
    ///
    /// Returns `Some((base, size, layers, offsets))` on success,
    /// `None` when the model has no expert layouts (non-MoE), the
    /// resident allocation fails, or no IoPool is available to load
    /// data. Caller is responsible for moving the returned fields
    /// into `PrefetchState.resident_moe_*` via the same unsafe Arc
    /// cast pattern that `activate_resident_ffn` uses.
    pub fn activate_resident_moe(
        &self,
    ) -> Option<(
        *mut u8,
        usize,
        std::collections::HashSet<u32>,
        HashMap<String, usize>,
    )> {
        self.activate_resident_moe_capped(0)
    }

    /// Partial-residency variant of [`Self::activate_resident_moe`]
    /// constrained to at most `max_bytes` of resident allocation.
    /// Selects layers in ascending layer-index order until adding the
    /// next layer would exceed `max_bytes`. `max_bytes == 0` is
    /// treated as "unlimited" (Mode 1 behaviour).
    pub fn activate_resident_moe_capped(
        &self,
        max_bytes: usize,
    ) -> Option<(
        *mut u8,
        usize,
        std::collections::HashSet<u32>,
        HashMap<String, usize>,
    )> {
        if self.expert_layouts.is_empty() {
            return None;
        }

        // Collect layers in ascending index order so partial residency
        // is deterministic.
        let mut layer_indices: Vec<u32> = self.expert_layouts.keys().copied().collect();
        layer_indices.sort();

        // Compute total size + per-tensor offsets up to the budget.
        let mut total_size: usize = 0;
        let mut offsets: HashMap<String, usize> = HashMap::new();
        let mut resident_layers = std::collections::HashSet::new();

        'outer: for &layer_idx in &layer_indices {
            let layouts = match self.expert_layouts.get(&layer_idx) {
                Some(l) => l,
                None => continue,
            };
            // Pre-compute this layer's contribution so we can stop
            // BEFORE growing past the cap (we never want a half-loaded
            // layer that mixes resident and streaming for its 3 fused
            // tensors — the eval_callback short-circuit is per-layer).
            let mut layer_added = 0usize;
            for layout in layouts {
                layer_added += layout.total_size;
                // page-align between tensors
                layer_added = (layer_added + 4095) & !4095;
            }
            if max_bytes > 0 && total_size + layer_added > max_bytes {
                // Stop here; remaining layers stay streaming.
                break 'outer;
            }
            for layout in layouts {
                offsets.insert(layout.tensor_name.clone(), total_size);
                total_size += layout.total_size;
                total_size = (total_size + 4095) & !4095;
            }
            resident_layers.insert(layer_idx);
        }

        if total_size == 0 {
            return None;
        }

        tracing::info!(
            "Resident MoE: requesting {:.1} GB for {} layers ({} fused tensors)",
            total_size as f64 / 1e9,
            resident_layers.len(),
            offsets.len(),
        );

        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            tracing::warn!(
                "Resident MoE allocation failed ({:.1} GB) — falling back to streaming",
                total_size as f64 / 1e9,
            );
            return None;
        }
        let base = base as *mut u8;

        // Load every expert of every streamed layer via the IoPool.
        // Build region list: one task per fused tensor (preserves worker
        // fan-out), all regions cover ALL 8 experts of that tensor.
        let mut all_regions: Vec<Vec<(usize, usize, u64)>> = Vec::new();
        for (_, layouts) in &self.expert_layouts {
            for layout in layouts {
                let base_off = match offsets.get(&layout.tensor_name) {
                    Some(&o) => o,
                    None => continue,
                };
                let mut regions = Vec::with_capacity(layout.num_experts as usize);
                for eid in 0..layout.num_experts {
                    let mapped_eid = layout
                        .expert_permutation
                        .as_ref()
                        .and_then(|p| p.get(eid as usize).copied())
                        .unwrap_or(eid);
                    let pool_dest = base_off + (mapped_eid as usize) * layout.expert_stride;
                    regions.push((
                        pool_dest,
                        layout.expert_stride,
                        layout.expert_file_offset(eid),
                    ));
                }
                if !regions.is_empty() {
                    all_regions.push(regions);
                }
            }
        }

        if all_regions.is_empty() {
            unsafe {
                libc::munmap(base as *mut libc::c_void, total_size);
            }
            return None;
        }

        let load_start = Instant::now();
        let sentinel_layer = self.num_layers + 2;
        {
            let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
            status.insert(sentinel_layer, LayerStatus::Loading);
        }

        let completion = Arc::new(IoCompletion {
            remaining: AtomicUsize::new(all_regions.len()),
            layer_idx: sentinel_layer,
            update_status: true,
        });

        {
            let pool_lock = lock_or_recover(&self.io_pool, "PrefetchState.io_pool");
            let pool = match pool_lock.as_ref() {
                Some(p) if p.tx.is_some() => p,
                _ => {
                    tracing::warn!(
                        "Resident MoE: IoPool not available — releasing buffer and falling back"
                    );
                    drop(pool_lock);
                    unsafe {
                        libc::munmap(base as *mut libc::c_void, total_size);
                    }
                    return None;
                }
            };
            for regions in all_regions {
                pool.submit(IoPoolTask {
                    regions,
                    base,
                    base_limit: total_size,
                    tag: "resident_moe",
                    completion: completion.clone(),
                    cache_marks: Vec::new(),
                });
            }
        }

        // Block until all tasks complete.
        let mut status = lock_or_recover(&self.layer_status, "PrefetchState.layer_status");
        while status.get(&sentinel_layer).copied() != Some(LayerStatus::Loaded) {
            status = self
                .layer_notify
                .wait(status)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        status.remove(&sentinel_layer);
        drop(status);

        let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
        let throughput_gbps = total_size as f64 / 1e9 / (load_ms / 1000.0);
        tracing::info!(
            "Resident MoE loaded: {:.1} GB in {:.1}s ({:.2} GB/s)",
            total_size as f64 / 1e9,
            load_ms / 1000.0,
            throughput_gbps,
        );

        // Rewrite tensor->data for every fused tensor to point into the
        // resident buffer. Subsequent eval_callback for these layers
        // will see the data already in place and skip the streaming path.
        for (name, &offset) in &offsets {
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data = base.add(offset) as *mut c_void;
                    }
                }
            }
        }

        Some((base, total_size, resident_layers, offsets))
    }

    /// Rewrite tensor->data for a layer's fused MoE tensors back to the
    /// resident MoE buffer. Called by eval_callback when the layer is
    /// in `resident_moe_layers` — no pool slot allocation, no pread.
    fn rewrite_resident_moe_ptrs(&self, layer_idx: u32) {
        let layouts = match self.expert_layouts.get(&layer_idx) {
            Some(l) => l,
            None => return,
        };
        if self.resident_moe_base.is_null() {
            return;
        }
        for layout in layouts {
            if let Some(&offset) = self.resident_moe_offsets.get(&layout.tensor_name) {
                if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                    if !tensor_ptr.is_null() {
                        unsafe {
                            (*tensor_ptr).data =
                                self.resident_moe_base.add(offset) as *mut c_void;
                        }
                    }
                }
            }
        }
    }

    /// Rewrite tensor->data for resident FFN layers to the permanent resident buffer.
    fn rewrite_resident_ffn_ptrs(&self, layer_idx: u32) {
        let layouts = match self.dense_ffn_layouts.get(&layer_idx) {
            Some(l) => l,
            None => return,
        };

        if self.resident_ffn_base.is_null() {
            return;
        }

        for layout in layouts {
            if let Some(&offset) = self.resident_ffn_offsets.get(&layout.tensor_name) {
                if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                    if !tensor_ptr.is_null() {
                        unsafe {
                            (*tensor_ptr).data =
                                self.resident_ffn_base.add(offset) as *mut c_void;
                        }
                    }
                }
            }
        }
    }

    /// Rewrite tensor->data for dense FFN tensors to their current pool slots.
    fn rewrite_dense_ffn_ptrs(&self, layer_idx: u32) {
        let layouts = match self.dense_ffn_layouts.get(&layer_idx) {
            Some(l) => l,
            None => return,
        };

        let pool = self.expert_pool.lock().unwrap();
        let pool = match pool.as_ref() {
            Some(p) => p,
            None => return,
        };

        let slot_offsets: Vec<usize> = match pool.layer_slots.get(&layer_idx) {
            Some(slots) => slots.iter().map(|&s| s * pool.slot_size).collect(),
            None => return,
        };

        for (i, layout) in layouts.iter().enumerate() {
            if i >= slot_offsets.len() {
                break;
            }
            if let Some(&tensor_ptr) = self.fused_tensor_ptrs.get(&layout.tensor_name) {
                if !tensor_ptr.is_null() {
                    unsafe {
                        (*tensor_ptr).data =
                            pool.pool_base.add(slot_offsets[i]) as *mut c_void;
                    }
                }
            }
        }
    }

    /// Persist the in-memory CoActivationMatrix to its canonical path
    /// under `~/.hypura/coactivation/<model-hash>/`. Called at end of
    /// run by `generate_with_nvme_scheduling` so the next invocation
    /// can warm-cache from disk via `warm_cache_from_coactivation`,
    /// cutting the cold-start stall observed in P2-D2 baselines (47
    /// stalls × ~44ms = 2065ms on Mixtral token 1).
    ///
    /// Silent on failure — losing co-activation data is a perf
    /// degradation, not a correctness issue. Records reason at debug
    /// level so investigators can find it.
    pub fn persist_coactivation(&self) {
        let co_act = match self.co_activation.lock() {
            Ok(g) => g,
            Err(_) => {
                tracing::debug!("co_activation mutex poisoned; skipping persist");
                return;
            }
        };
        if !co_act.has_data() {
            tracing::debug!("co_activation matrix has no data; skipping persist");
            return;
        }
        let path = crate::cache::coactivation::CoActivationMatrix::persistence_path(
            &self.model_path,
        );
        match co_act.save(&path) {
            Ok(()) => tracing::info!(
                "co-activation matrix persisted: {} (next run can warm-cache)",
                path.display()
            ),
            Err(e) => tracing::debug!(
                "co-activation persist failed at {}: {e}",
                path.display()
            ),
        }
    }

    /// Warm the neuron cache by pre-loading the most frequently activated experts
    /// from co-activation data. Reduces first-token stalls in expert-streaming mode.
    pub fn warm_cache_from_coactivation(&self) {
        let co_act = self.co_activation.lock().unwrap();
        if !co_act.has_data() {
            tracing::info!("No co-activation data available for cache warming");
            return;
        }

        // Empirical finding from the P2-D2 warm baseline (phase8_logs/
        // mixtral_n1_b16_t16_warm_*.json): naive top-K warming with
        // `num_to_load = num_experts_used` actually regresses token-1
        // latency from 2066ms to 3888ms on Mixtral. The warming itself
        // costs ~19 GB of speculative reads, and warmed experts conflict
        // with prompt-actual selection (evictions 71 vs 10 cold).
        //
        // Conservative fix: warm only `min(num_experts_used, 1)` per
        // layer — just the single most-frequently-activated expert per
        // layer. Cheaper warmup, still gives prefetch a head-start on
        // the dominant expert, and leaves cache headroom for the
        // prompt-actual selection.
        //
        // Default OFF after empirical regression measured in the
        // phase8_logs/mixtral_n1_b16_t16_warm_*.json + smartwarm_warm_*
        // entries: warming made Mixtral *slower* (token-1: 2066ms →
        // 3888ms with top-K warming, and 2430ms with 1-expert-per-layer
        // warming). The HYPURA_CACHE_WARMING=on knob keeps the code
        // path exercised so a future confidence-thresholded warming
        // policy can be A/B'd against the off baseline.
        let warm_enabled = std::env::var("HYPURA_CACHE_WARMING")
            .map(|v| v == "on" || v == "1" || v == "true")
            .unwrap_or(false);
        if !warm_enabled {
            tracing::info!(
                "Cache warming disabled (default off; set HYPURA_CACHE_WARMING=on to re-enable)"
            );
            return;
        }

        // F1 (smart warming policy): only warm experts whose
        // single-expert frequency dominates their layer.
        //
        // Step 8: default confidence lowered from 0.5 to
        // (1.0 / num_experts) + epsilon. On Mixtral (8 experts, near-
        // uniform router) the natural per-expert observation rate is
        // 1/8 = 0.125 — the old 0.5 threshold demanded a 4× over-uniform
        // skew which essentially never fires. The new default (~0.15)
        // catches experts that are 20% above uniform, which is the
        // regime co-activation tracking actually populates within a few
        // hundred tokens. Override via HYPURA_WARM_CONFIDENCE.
        let dyn_default_conf = if self.num_experts_total > 0 {
            (1.0_f64 / self.num_experts_total as f64) + 0.025
        } else {
            0.5
        };
        let confidence_threshold = std::env::var("HYPURA_WARM_CONFIDENCE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(dyn_default_conf);
        // Step 8: load up to `num_experts_used` per layer (previously 1).
        // Combined with the lower confidence threshold this actually
        // populates the cache when warming is enabled, instead of
        // pre-loading exactly 1 expert at a near-impossible threshold.
        let num_to_load: usize = (self.num_experts_used as usize).max(1);
        let mut layers_warmed = 0u32;
        let mut experts_loaded = 0u32;

        for (&layer_idx, _) in &self.expert_layouts {
            // Get top-K experts by self-activation frequency (diagonal of layer_counts)
            let layer_counts = co_act.layer_counts();
            let l = layer_idx as usize;
            if l >= layer_counts.len() {
                continue;
            }

            let mut freq: Vec<(u32, u32)> = (0..self.num_experts_total)
                .map(|e| {
                    let count = if (e as usize) < layer_counts[l].len() {
                        layer_counts[l][e as usize][e as usize]
                    } else {
                        0
                    };
                    (e, count)
                })
                .collect();
            freq.sort_by(|a, b| b.1.cmp(&a.1));

            let total: u32 = freq.iter().map(|(_, c)| *c).sum();
            let top_experts: Vec<u32> = freq
                .iter()
                .take(num_to_load)
                .filter(|(_, count)| {
                    // Confidence gate: only admit if this expert
                    // dominates layer-level observations beyond the
                    // configured threshold.
                    *count > 0
                        && total > 0
                        && (*count as f64 / total as f64) >= confidence_threshold
                })
                .map(|(eid, _)| *eid)
                .collect();

            if top_experts.is_empty() {
                continue;
            }

            // Store as predicted experts so the eval_callback uses them
            self.selected_experts
                .lock()
                .unwrap()
                .insert(layer_idx, top_experts.clone());

            // Pre-load into pool
            self.ensure_experts_loaded(layer_idx, &top_experts);

            experts_loaded += top_experts.len() as u32;
            layers_warmed += 1;
        }

        if layers_warmed > 0 {
            tracing::info!(
                "Cache warmed: {experts_loaded} experts across {layers_warmed} layers from co-activation data"
            );
        }
    }

    /// Enable I/O tracing for diagnostic analysis.
    pub fn enable_trace(&self) {
        self.trace_enabled.store(true, Ordering::Relaxed);
    }

    /// Record a decode completion event (called from inference loop).
    pub fn record_decode(&self, decode_ms: f64) {
        if self.trace_enabled.load(Ordering::Relaxed) {
            self.trace.record(TraceEvent::DecodeComplete { decode_ms });
        }
    }

    /// Print a summary of the I/O trace after inference.
    pub fn print_trace_summary(&self) {
        let events = self.trace.events.lock().unwrap();
        if events.is_empty() {
            return;
        }

        let mut total_stall_ms = 0.0;
        let mut total_decode_ms = 0.0;
        let mut stall_count = 0u32;
        let mut hit_count = 0u32;
        let mut total_io_bytes = 0u64;
        let mut total_io_ms = 0.0;
        let mut decode_count = 0u32;
        let mut release_count = 0u32;

        for (_, event) in events.iter() {
            match event {
                TraceEvent::LayerHit(_) => hit_count += 1,
                TraceEvent::LayerStall { wait_ms, .. } => {
                    stall_count += 1;
                    total_stall_ms += wait_ms;
                }
                TraceEvent::LoadComplete { bytes, io_ms, .. } => {
                    total_io_bytes += bytes;
                    total_io_ms += io_ms;
                }
                TraceEvent::Released(_) => release_count += 1,
                TraceEvent::DecodeComplete { decode_ms } => {
                    decode_count += 1;
                    total_decode_ms += decode_ms;
                }
            }
        }

        let total_wall_ms = events.last().map_or(0.0, |(ms, _)| *ms);
        let accounted_ms = total_stall_ms + total_decode_ms;
        let dead_ms = (total_wall_ms - accounted_ms).max(0.0);
        let effective_bw = if total_io_ms > 0.0 {
            total_io_bytes as f64 / (total_io_ms / 1000.0) / 1e9
        } else {
            0.0
        };

        println!();
        println!("I/O Trace Summary ({decode_count} tokens):");
        println!("────────────────────────────────────────────────");
        println!(
            "  Layer requests: {} hit (prefetch ready), {} stalled (had to wait)",
            hit_count, stall_count
        );
        if stall_count > 0 {
            println!(
                "  Avg stall per layer:  {:.1} ms",
                total_stall_ms / stall_count as f64
            );
        }
        println!("  Total I/O stall:      {:.1} ms ({:.0}%)",
            total_stall_ms,
            if total_wall_ms > 0.0 { total_stall_ms / total_wall_ms * 100.0 } else { 0.0 }
        );
        println!("  Total decode (compute):{:.1} ms ({:.0}%)",
            total_decode_ms,
            if total_wall_ms > 0.0 { total_decode_ms / total_wall_ms * 100.0 } else { 0.0 }
        );
        println!("  Dead time (other):    {:.1} ms ({:.0}%)",
            dead_ms,
            if total_wall_ms > 0.0 { dead_ms / total_wall_ms * 100.0 } else { 0.0 }
        );
        println!("  Layers released:      {release_count}");
        println!(
            "  I/O pool throughput:  {:.2} GB/s ({:.1} GB in {:.1}ms worker time)",
            effective_bw,
            total_io_bytes as f64 / 1e9,
            total_io_ms
        );
        println!("  Wall time:            {:.1} ms", total_wall_ms);

        // Per-token breakdown for first 3 tokens
        let mut token_events: Vec<Vec<&(f64, TraceEvent)>> = Vec::new();
        let mut current_token: Vec<&(f64, TraceEvent)> = Vec::new();
        for entry in events.iter() {
            current_token.push(entry);
            if matches!(entry.1, TraceEvent::DecodeComplete { .. }) {
                token_events.push(std::mem::take(&mut current_token));
            }
        }

        let show_tokens = token_events.len().min(3);
        if show_tokens > 0 {
            println!();
            println!("  Per-token detail (first {show_tokens}):");
        }
        for (tok_i, tok) in token_events.iter().take(show_tokens).enumerate() {
            let tok_stalls: Vec<_> = tok
                .iter()
                .filter_map(|(_, e)| match e {
                    TraceEvent::LayerStall { layer, wait_ms } => Some((*layer, *wait_ms)),
                    _ => None,
                })
                .collect();
            let tok_hits = tok
                .iter()
                .filter(|(_, e)| matches!(e, TraceEvent::LayerHit(_)))
                .count();
            let tok_decode = tok.iter().find_map(|(_, e)| match e {
                TraceEvent::DecodeComplete { decode_ms } => Some(*decode_ms),
                _ => None,
            });
            let tok_stall_total: f64 = tok_stalls.iter().map(|(_, ms)| ms).sum();

            println!(
                "    Token {}: decode={:.0}ms, stalls={} ({:.0}ms total), hits={}",
                tok_i + 1,
                tok_decode.unwrap_or(0.0),
                tok_stalls.len(),
                tok_stall_total,
                tok_hits,
            );
            // Show individual stalls for first token
            if tok_i == 0 {
                for (layer, wait_ms) in &tok_stalls {
                    let layer_bytes: u64 = self
                        .layer_regions
                        .get(layer)
                        .map_or(0, |r| r.iter().map(|x| x.1 as u64).sum());
                    let bw = if *wait_ms > 0.0 {
                        layer_bytes as f64 / (*wait_ms / 1000.0) / 1e9
                    } else {
                        0.0
                    };
                    println!(
                        "      Layer {layer}: stall {wait_ms:.0}ms ({:.0} MB, {bw:.2} GB/s)",
                        layer_bytes as f64 / 1e6,
                    );
                }
            }
        }
        println!();
    }
}

impl Drop for PrefetchState {
    fn drop(&mut self) {
        // Save co-activation data on shutdown
        let co_activation = self.co_activation.lock().unwrap();
        if co_activation.has_data() {
            let path = CoActivationMatrix::persistence_path(&self.model_path);
            if let Err(e) = co_activation.save(&path) {
                tracing::warn!("Failed to save co-activation data: {e}");
            } else {
                tracing::info!("Co-activation data saved to {}", path.display());
            }
        }
        // Release resident FFN buffer
        if !self.resident_ffn_base.is_null() && self.resident_ffn_size > 0 {
            unsafe {
                libc::munmap(
                    self.resident_ffn_base as *mut libc::c_void,
                    self.resident_ffn_size,
                );
            }
        }
        // E4.2: release resident MoE buffer
        if !self.resident_moe_base.is_null() && self.resident_moe_size > 0 {
            unsafe {
                libc::munmap(
                    self.resident_moe_base as *mut libc::c_void,
                    self.resident_moe_size,
                );
            }
        }
    }
}

/// Expert pool for expert-streaming mode: small mmap'd buffer where expert
/// tensor data is dynamically loaded into reusable slots.
pub struct ExpertPool {
    pub pool_base: *mut u8,
    pub pool_size: usize,
    pub slot_size: usize,
    pub num_slots: usize,
    /// Which slot each layer's tensors currently occupy: layer -> [slot indices]
    pub layer_slots: HashMap<u32, Vec<usize>>,
    /// Free slot indices (LIFO)
    pub free_slots: Vec<usize>,
    /// D1 counters (P3-D1.2): per-slot admission count and per-evicted-
    /// layer eviction count. Ratio answers the D2 sizing-vs-policy
    /// question: evictions/admissions ≈ 1.0 means pool is recycling on
    /// every admit (sizing bug); ratio << 1 means evictions are rare
    /// relative to admits (policy bug evicting hot experts).
    pub admissions: AtomicU64,
    pub evictions: AtomicU64,
    // Phase 6: removed in_use_per_layer (Phase A's per-layer refcount).
    // The eviction race is now protected by PrefetchState's two atomics
    // current_layer + prev_active_layer, which the allocator reads
    // through `current_layer` + `prev_active_layer` parameters. No
    // mutex on the hot path, no leak on ASK imbalance.
    //
    // Phase 7 (valgrind fix): the IoPool's in_flight counter, mirrored
    // here so allocate_layer can wait for queued tasks to drain
    // before evicting. Required because submit_*_load queues tasks
    // with slot offsets; if a slot gets reassigned (via release_layer
    // + MADV_FREE) while a task is still pending, the worker
    // pread()s into the wrong layer's slot. The result is heap
    // corruption that manifests as SIGSEGV inside ggml's MoE
    // matmul (`ggml_vec_dot_q3_K_q8_K`) ~33% of the time on
    // Mixtral. See findings.md §17.
    io_in_flight: Option<Arc<IoInFlight>>,
}

unsafe impl Send for ExpertPool {}
unsafe impl Sync for ExpertPool {}

impl ExpertPool {
    pub fn new(pool_base: *mut u8, pool_size: usize, slot_size: usize) -> Self {
        let num_slots = pool_size / slot_size;
        let free_slots = (0..num_slots).rev().collect();
        Self {
            pool_base,
            pool_size,
            slot_size,
            num_slots,
            layer_slots: HashMap::new(),
            free_slots,
            admissions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            io_in_flight: None,
        }
    }

    /// Phase 7: attach the IoPool's in-flight counter so the allocator
    /// can spin-wait for queued tasks to drain before any eviction.
    /// Called by `start_io_pool` once the IoPool exists.
    pub(crate) fn attach_io_in_flight(&mut self, in_flight: Arc<IoInFlight>) {
        self.io_in_flight = Some(in_flight);
    }

    /// Wait until every queued + in-flight IoPool task has completed.
    /// Called before eviction so pending pread cannot target a slot
    /// that is about to be reassigned.
    ///
    /// This is the primary cause of the 60% CPU trough observed in
    /// bench-with-snapshot profiles: every pool-slot eviction blocks
    /// the inference thread here until ALL in-flight preads finish,
    /// even those targeting unrelated slots.  The proper fix (audit R2)
    /// is per-slot generation counters: each IoPoolTask carries the
    /// generation of its target slot; `drain_io` can then wait only for
    /// tasks whose slot matches the one being evicted, letting other
    /// workers continue.  Until R2 lands, this drains globally.
    fn drain_io(&self) {
        if let Some(ref in_flight) = self.io_in_flight {
            let t0 = std::time::Instant::now();
            in_flight.wait_zero();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if elapsed_ms > 1.0 {
                tracing::debug!(
                    "drain_io stall: {:.1} ms (audit R2: per-slot generation counters \
                     would scope this wait to the evicted slot only)",
                    elapsed_ms
                );
            }
        }
    }

    /// Allocate slots for a layer. Returns pool byte offsets for each slot.
    ///
    /// Phase 6 (replaces Phase A refcount): eviction filter is the
    /// 2-layer sliding window `(current_layer, prev_active_layer)` from
    /// PrefetchState's atomics. Neither layer is evicted because both
    /// may still be referenced by in-flight ggml compute (current
    /// directly, prev via residual / attention paths).
    pub fn allocate_layer(
        &mut self,
        layer_idx: u32,
        num_tensors: usize,
        current_layer: u32,
        prev_active_layer: i32,
    ) -> Vec<usize> {
        let (offsets, _evicted) = self.allocate_layer_with_hint(
            layer_idx,
            num_tensors,
            current_layer,
            prev_active_layer,
            &[],
        );
        offsets
    }

    /// Allocate slots, preferring NOT to evict layers in `keep_hint`.
    ///
    /// Returns `(slot_offsets, evicted_layers)`. The second member
    /// names every layer whose slots were actually reassigned during
    /// this call so the caller can synchronise dependent state
    /// (e.g. `NeuronCache::evict_layer`) with the pool's truth —
    /// closes the cache/pool desync bug where callers were
    /// speculatively pre-evicting cache entries for candidates the
    /// allocator did not actually choose.
    pub fn allocate_layer_with_hint(
        &mut self,
        layer_idx: u32,
        num_tensors: usize,
        current_layer: u32,
        prev_active_layer: i32,
        keep_hint: &[u32],
    ) -> (Vec<usize>, Vec<u32>) {
        if let Some(existing) = self.layer_slots.get(&layer_idx) {
            return (existing.iter().map(|&s| s * self.slot_size).collect(), Vec::new());
        }

        let mut slots = Vec::with_capacity(num_tensors);
        let mut evicted: Vec<u32> = Vec::new();
        for _ in 0..num_tensors {
            if let Some(slot) = self.free_slots.pop() {
                slots.push(slot);
            } else {
                // Pool full — evict, preferring layers outside the
                // 2-layer compute window AND outside `keep_hint`.
                let evictable: Vec<u32> = self
                    .layer_slots
                    .keys()
                    .copied()
                    .filter(|&l| {
                        l != layer_idx
                            && l != current_layer
                            && (prev_active_layer < 0
                                || l != prev_active_layer as u32)
                    })
                    .collect();
                // Split evictable into "cold" (not in keep_hint) and
                // "warm" (in keep_hint). Prefer cold; fall back to warm.
                let (cold, warm): (Vec<u32>, Vec<u32>) =
                    evictable.iter().copied().partition(|l| !keep_hint.contains(l));
                let pick_from = if !cold.is_empty() { &cold } else { &warm };
                let victim = pick_from.iter().copied().min().unwrap_or_else(|| {
                    // No safe victim — pool too small. Falls back to
                    // unsafe eviction (NaN risk reappears) but is
                    // extremely rare with the 2-layer window vs the
                    // Phase A full-set refcount which hit this every
                    // ~5 tokens.
                    tracing::warn!(
                        "ExpertPool::allocate_layer: no safe victim for layer {} \
                         (current={}, prev={}); falling back to lowest-idx eviction.",
                        layer_idx,
                        current_layer,
                        prev_active_layer,
                    );
                    self.layer_slots
                        .keys()
                        .filter(|&&l| l != layer_idx)
                        .copied()
                        .min()
                        .unwrap_or(0)
                });
                // Phase 7 (valgrind fix): drain in-flight IoPool tasks
                // before releasing the victim's slot. Without this, a
                // queued pread for `victim` can write into the slot
                // after we reassign it to `layer_idx`, corrupting
                // the new layer's data mid-compute.
                self.drain_io();
                self.evictions.fetch_add(1, Ordering::Relaxed);
                self.release_layer(victim);
                // Only emit `victim` to `evicted` once even if multiple
                // slots are taken from the same layer — release_layer
                // frees ALL of victim's slots at once, so subsequent
                // iterations will pop from `free_slots` without
                // re-evicting.
                if !evicted.contains(&victim) {
                    evicted.push(victim);
                }
                let slot = self.free_slots.pop().expect("pool exhausted after eviction");
                slots.push(slot);
            }
        }
        self.admissions
            .fetch_add(num_tensors as u64, Ordering::Relaxed);
        let offsets: Vec<usize> = slots.iter().map(|&s| s * self.slot_size).collect();
        self.layer_slots.insert(layer_idx, slots);
        (offsets, evicted)
    }

    /// Release a layer's slots back to the free list.
    pub fn release_layer(&mut self, layer_idx: u32) {
        if let Some(slots) = self.layer_slots.remove(&layer_idx) {
            for slot in slots {
                // MADV_FREE the slot's pages
                unsafe {
                    libc::madvise(
                        self.pool_base.add(slot * self.slot_size) as *mut c_void,
                        self.slot_size,
                        libc::MADV_FREE,
                    );
                }
                self.free_slots.push(slot);
            }
        }
    }

    /// Get pool byte offset for a specific slot index.
    pub fn slot_offset(&self, slot_idx: usize) -> usize {
        slot_idx * self.slot_size
    }
}

/// Layout of a dense FFN tensor for pool-based streaming.
#[derive(Debug, Clone)]
pub struct DenseFfnLayout {
    pub tensor_name: String,
    pub layer_index: u32,
    pub file_offset: u64,
    pub size: usize,
}

/// Controls the custom Hypura buffer type for NVMe-tier tensors.
pub struct HypuraBuftController {
    buft_ptr: hypura_sys::ggml_backend_buffer_type_t,
    tensor_map: Arc<Mutex<HashMap<String, TensorLocation>>>,
    model_path: PathBuf,
    gguf_data_offset: u64,
    /// Buffer base pointer captured from C callback during model loading
    buffer_base: Mutex<Option<NonNull<u8>>>,
    /// Captured ggml_tensor* pointers for fused expert tensors (for data pointer rewriting)
    tensor_ptrs: Mutex<HashMap<String, *mut hypura_sys::ggml_tensor>>,
    /// Scratch buffer for dense FFN streaming: FFN tensor fread goes here instead of
    /// committing 22+ GB of anonymous mmap pages during model loading.
    loading_scratch: Mutex<*mut u8>,
    loading_scratch_size: AtomicUsize,
}

// SAFETY: buft_ptr used only from the creating thread; buffer_base accessed under Mutex
unsafe impl Send for HypuraBuftController {}
unsafe impl Sync for HypuraBuftController {}

impl HypuraBuftController {
    pub fn new(model_path: &Path, gguf: &GgufFile) -> Box<Self> {
        let tensor_map = Arc::new(Mutex::new(HashMap::new()));

        let mut controller = Box::new(Self {
            buft_ptr: std::ptr::null_mut(),
            tensor_map,
            model_path: model_path.to_path_buf(),
            gguf_data_offset: gguf.data_offset,
            buffer_base: Mutex::new(None),
            tensor_ptrs: Mutex::new(HashMap::new()),
            loading_scratch: Mutex::new(std::ptr::null_mut()),
            loading_scratch_size: AtomicUsize::new(0),
        });

        let rust_ctx = &*controller as *const Self as *mut c_void;
        let buft_ptr = unsafe {
            hypura_sys::hypura_buft_create(
                Some(on_tensor_loaded_cb),
                Some(on_tensor_init_cb),
                rust_ctx,
            )
        };
        controller.buft_ptr = buft_ptr;

        controller
    }

    pub fn buft_ptr(&self) -> hypura_sys::ggml_backend_buffer_type_t {
        self.buft_ptr
    }

    /// Enable scratch buffer for dense FFN streaming. Must be called BEFORE model loading.
    /// Allocates a scratch region sized to the largest FFN tensor. During init_tensor,
    /// FFN tensor->data is redirected here so fread doesn't commit ~22 GB of mmap pages.
    pub fn enable_dense_ffn_scratch(&self, gguf: &crate::model::gguf::GgufFile) {
        let max_ffn_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                let role = TensorRole::from_name(&t.name);
                matches!(
                    role,
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                )
            })
            .map(|t| t.size_bytes as usize)
            .max()
            .unwrap_or(0);

        if max_ffn_size == 0 {
            return;
        }

        let aligned = (max_ffn_size + 4095) & !4095;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            tracing::warn!("Failed to allocate FFN loading scratch ({aligned} bytes)");
            return;
        }

        *self.loading_scratch.lock().unwrap() = ptr as *mut u8;
        self.loading_scratch_size
            .store(aligned, Ordering::Relaxed);
        tracing::info!(
            "Dense FFN scratch: {:.1} MB (redirects fread away from {:.1} GB loading buffer)",
            aligned as f64 / 1e6,
            gguf.tensors
                .iter()
                .filter(|t| {
                    let role = TensorRole::from_name(&t.name);
                    matches!(role, TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown)
                })
                .map(|t| t.size_bytes)
                .sum::<u64>() as f64
                / 1e9,
        );
    }

    /// Free the loading scratch buffer (called after pool activation).
    fn release_scratch(&self) {
        let mut scratch = self.loading_scratch.lock().unwrap();
        let size = self.loading_scratch_size.swap(0, Ordering::Relaxed);
        if !scratch.is_null() && size > 0 {
            unsafe { libc::munmap(*scratch as *mut libc::c_void, size) };
            *scratch = std::ptr::null_mut();
        }
    }

    /// After model loading, correlate tensor map with GGUF file offsets
    /// and build the PrefetchState for use during inference.
    pub fn build_prefetch_state(
        &self,
        gguf: &GgufFile,
        num_layers: u32,
        nvme_layers: std::collections::HashSet<u32>,
    ) -> Arc<PrefetchState> {
        let mut map = self.tensor_map.lock().unwrap();

        // Fill in file offsets and layer indices from GGUF metadata
        for tensor_info in &gguf.tensors {
            if let Some(loc) = map.get_mut(&tensor_info.name) {
                loc.file_offset = self.gguf_data_offset + tensor_info.offset;
                loc.layer_index = tensor_info.layer_index;
            }
        }

        // Group by layer
        let mut layer_regions: HashMap<u32, Vec<(usize, usize, u64)>> = HashMap::new();
        for loc in map.values() {
            if let Some(layer) = loc.layer_index {
                layer_regions
                    .entry(layer)
                    .or_default()
                    .push((loc.offset_in_buffer, loc.size, loc.file_offset));
            }
        }

        // Sort regions within each layer by file offset for sequential I/O
        for regions in layer_regions.values_mut() {
            regions.sort_by_key(|&(_, _, file_offset)| file_offset);
        }

        // --- Build expert layouts and non-expert region maps ---
        let mut expert_layouts: HashMap<u32, Vec<ExpertLayout>> = HashMap::new();
        let mut non_expert_regions: HashMap<u32, Vec<(usize, usize, u64)>> = HashMap::new();
        let mut dense_ffn_layouts: HashMap<u32, Vec<DenseFfnLayout>> = HashMap::new();

        let num_experts_total = gguf.get_u32("expert_count").unwrap_or(0);
        let num_experts_used = gguf.get_u32("expert_used_count").unwrap_or(0);

        // Try to load expert permutations from sidecar file
        let perm_path = self.model_path.with_extension("permutations.json");
        let permutations: HashMap<u32, Vec<u32>> = if perm_path.exists() {
            match std::fs::read_to_string(&perm_path) {
                Ok(json) => {
                    let forward: HashMap<u32, Vec<u32>> =
                        serde_json::from_str(&json).unwrap_or_default();
                    if !forward.is_empty() {
                        tracing::info!(
                            "Loaded expert permutations from {}",
                            perm_path.display()
                        );
                    }
                    // Invert: forward[phys_pos] = logical_id → inverse[logical_id] = phys_pos
                    forward
                        .into_iter()
                        .map(|(layer, fwd)| {
                            let mut inv = vec![0u32; fwd.len()];
                            for (phys, &logical) in fwd.iter().enumerate() {
                                if (logical as usize) < inv.len() {
                                    inv[logical as usize] = phys as u32;
                                }
                            }
                            (layer, inv)
                        })
                        .collect()
                }
                Err(_) => HashMap::new(),
            }
        } else {
            HashMap::new()
        };

        for tensor_info in &gguf.tensors {
            let layer_idx = match tensor_info.layer_index {
                Some(l) => l,
                None => continue,
            };

            let loc = match map.get(&tensor_info.name) {
                Some(l) => l,
                None => continue,
            };

            let role = TensorRole::from_name(&tensor_info.name);

            match role {
                TensorRole::MoeFusedExperts if num_experts_total > 0 => {
                    let expert_stride = loc.size / num_experts_total as usize;
                    expert_layouts.entry(layer_idx).or_default().push(ExpertLayout {
                        tensor_name: tensor_info.name.clone(),
                        layer_index: layer_idx,
                        num_experts: num_experts_total,
                        expert_stride,
                        file_offset: loc.file_offset,
                        buffer_offset: loc.offset_in_buffer,
                        total_size: loc.size,
                        expert_permutation: permutations.get(&layer_idx).cloned(),
                    });
                }
                TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                    if num_experts_total == 0 =>
                {
                    // Dense FFN tensor — track for pool-based streaming
                    dense_ffn_layouts
                        .entry(layer_idx)
                        .or_default()
                        .push(DenseFfnLayout {
                            tensor_name: tensor_info.name.clone(),
                            layer_index: layer_idx,
                            file_offset: loc.file_offset,
                            size: loc.size,
                        });
                }
                _ => {
                    non_expert_regions
                        .entry(layer_idx)
                        .or_default()
                        .push((loc.offset_in_buffer, loc.size, loc.file_offset));
                }
            }
        }

        non_expert_regions.retain(|layer, _| expert_layouts.contains_key(layer));

        for regions in non_expert_regions.values_mut() {
            regions.sort_by_key(|&(_, _, file_offset)| file_offset);
        }

        if !expert_layouts.is_empty() {
            let total_expert_tensors: usize = expert_layouts.values().map(|v| v.len()).sum();
            tracing::info!(
                "MoE expert layouts: {} fused tensors across {} layers ({} experts, {} used/token)",
                total_expert_tensors,
                expert_layouts.len(),
                num_experts_total,
                num_experts_used,
            );
        }

        let layer_status: HashMap<u32, LayerStatus> = layer_regions
            .keys()
            .map(|&k| (k, LayerStatus::NotLoaded))
            .collect();

        let buffer_base = self
            .buffer_base
            .lock()
            .unwrap()
            .map(|p| p.as_ptr())
            .unwrap_or(std::ptr::null_mut());

        let mut sorted_nvme_layers: Vec<u32> = nvme_layers.iter().copied().collect();
        sorted_nvme_layers.sort();

        let moe_nvme_layer_count = sorted_nvme_layers
            .iter()
            .filter(|l| expert_layouts.contains_key(l))
            .count();
        let expert_tensor_types = 3;
        let hot_experts = 3;
        let cache_capacity = moe_nvme_layer_count * expert_tensor_types * hot_experts;
        let cache_capacity = cache_capacity.max(16);

        // Load or create co-activation matrix
        let co_activation = if num_experts_total > 0 {
            let co_path = CoActivationMatrix::persistence_path(&self.model_path);
            match CoActivationMatrix::load(&co_path) {
                Ok(matrix) => {
                    tracing::info!("Loaded co-activation data from {}", co_path.display());
                    matrix
                }
                Err(_) => CoActivationMatrix::new(num_layers, num_experts_total),
            }
        } else {
            CoActivationMatrix::new(num_layers, num_experts_total.max(1))
        };

        Arc::new(PrefetchState {
            current_layer: AtomicI32::new(-1),
            prev_active_layer: AtomicI32::new(-1),
            tensor_map: map.clone(),
            model_path: self.model_path.clone(),
            buffer_base: Mutex::new(NonNull::new(buffer_base)),
            layer_regions,
            layer_status: Mutex::new(layer_status),
            layer_notify: Condvar::new(),
            num_layers,
            prefetch_enabled: AtomicBool::new(true),
            io_pool: Mutex::new(None),
            nvme_layers,
            keep_nvme_resident: AtomicBool::new(false),
            sorted_nvme_layers,
            expert_layouts,
            non_expert_regions,
            selected_experts: Mutex::new(HashMap::new()),
            num_experts_used,
            num_experts_total,
            last_router_n_tokens: AtomicU32::new(0),
            neuron_cache: Mutex::new(NeuronCache::new(cache_capacity)),
            debug_logged_tensors: AtomicI32::new(0),
            co_activation: Mutex::new(co_activation),
            prev_layer_experts: Mutex::new(None),
            expert_streaming: AtomicBool::new(false),
            dense_ffn_streaming: AtomicBool::new(false),
            dense_ffn_layouts,
            dense_ffn_lookahead: 3, // default, updated after pool activation
            expert_pool: Mutex::new(None),
            fused_tensor_ptrs: HashMap::new(),
            resident_ffn_layers: std::collections::HashSet::new(),
            resident_ffn_base: std::ptr::null_mut(),
            resident_ffn_size: 0,
            resident_ffn_offsets: HashMap::new(),
            resident_moe_layers: std::collections::HashSet::new(),
            resident_moe_base: std::ptr::null_mut(),
            resident_moe_size: 0,
            resident_moe_offsets: HashMap::new(),
            trace_enabled: AtomicBool::new(false),
            trace: IoTrace::new(),
        })
    }

    pub fn tensor_map(&self) -> Arc<Mutex<HashMap<String, TensorLocation>>> {
        self.tensor_map.clone()
    }

    /// Activate pool buffer for expert-streaming mode. Allocates a small pool,
    /// rewrites fused expert tensor->data pointers to pool slots, then releases
    /// the original large loading buffer. Returns the ExpertPool.
    pub fn activate_expert_pool(
        &self,
        gguf: &GgufFile,
        _num_experts: u32,
        num_slots: usize,
    ) -> anyhow::Result<ExpertPool> {
        let buffer = unsafe { hypura_sys::hypura_buft_get_last_buffer(self.buft_ptr) };
        anyhow::ensure!(!buffer.is_null(), "No buffer allocated");

        // Determine slot size from the largest fused expert tensor
        let slot_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                let role = TensorRole::from_name(&t.name);
                matches!(role, TensorRole::MoeFusedExperts)
            })
            .map(|t| t.size_bytes as usize)
            .max()
            .unwrap_or(0);

        anyhow::ensure!(slot_size > 0, "No fused expert tensors found");

        // Caller provides slot count based on available memory.
        let pool_size = num_slots * slot_size;

        tracing::info!(
            "Expert pool: {} slots × {:.1} MB = {:.1} MB total",
            num_slots,
            slot_size as f64 / 1e6,
            pool_size as f64 / 1e6,
        );

        // Initialize pool in C
        let ret = unsafe { hypura_sys::hypura_buffer_init_pool(buffer, pool_size) };
        anyhow::ensure!(ret == 0, "Failed to allocate expert pool ({pool_size} bytes)");

        let pool_base =
            unsafe { hypura_sys::hypura_buffer_get_pool_base(buffer) } as *mut u8;
        anyhow::ensure!(!pool_base.is_null(), "Pool base is null");

        // Rewrite tensor->data for all fused expert tensors to point into the pool.
        // Initially all point to slot 0 (arbitrary valid address within pool).
        // The eval_callback will assign real slots before compute.
        let tensor_ptrs = self.tensor_ptrs.lock().unwrap();
        for (name, &ptr) in tensor_ptrs.iter() {
            if !ptr.is_null() {
                unsafe {
                    (*ptr).data = pool_base as *mut c_void;
                }
                tracing::trace!("Rewrote tensor->data for {name} to pool base");
            }
        }

        // Release the original large loading buffer
        unsafe { hypura_sys::hypura_buffer_release_loading_buffer(buffer) };
        tracing::info!("Released loading buffer, pool active");

        // Phase 8 (max=1 fix): NULL the controller's stale buffer_base so
        // any later call to submit_expert_load_with_status /
        // submit_layer_load / submit_layer_load_prefetch will short-circuit
        // on `if base.is_null() { return; }` rather than pread()ing into
        // the now-freed loading buffer's address range. Pread'ing freed
        // memory was corrupting kernel-reassigned pages including
        // adjacent IoPool worker stacks, producing the ~33%
        // SIGSEGV-on-max=1 with garbage rbx at Parker::park entry.
        // See findings.md §18.
        self.buffer_base.lock().unwrap().take();

        let pool = ExpertPool::new(pool_base, pool_size, slot_size);
        // Phase 7 (valgrind fix): in_flight attach happens later in
        // PrefetchState::start_io_pool after this pool is stored.

        Ok(pool)
    }

    /// Activate pool buffer for dense FFN streaming. Same as expert pool but sized
    /// for individual FFN tensors (gate, up, down) rather than fused expert tensors.
    pub fn activate_dense_ffn_pool(
        &self,
        gguf: &GgufFile,
        num_slots: usize,
    ) -> anyhow::Result<ExpertPool> {
        let buffer = unsafe { hypura_sys::hypura_buft_get_last_buffer(self.buft_ptr) };
        anyhow::ensure!(!buffer.is_null(), "No buffer allocated");

        // Slot size = largest FFN tensor
        let slot_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                let role = TensorRole::from_name(&t.name);
                matches!(
                    role,
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                )
            })
            .map(|t| t.size_bytes as usize)
            .max()
            .unwrap_or(0);

        anyhow::ensure!(slot_size > 0, "No FFN tensors found");

        // Caller provides slot count based on available memory.
        let pool_size = num_slots * slot_size;

        tracing::info!(
            "Dense FFN pool: {} slots × {:.1} MB = {:.1} MB total",
            num_slots,
            slot_size as f64 / 1e6,
            pool_size as f64 / 1e6,
        );

        let ret = unsafe { hypura_sys::hypura_buffer_init_pool(buffer, pool_size) };
        anyhow::ensure!(ret == 0, "Failed to allocate FFN pool ({pool_size} bytes)");

        let pool_base =
            unsafe { hypura_sys::hypura_buffer_get_pool_base(buffer) } as *mut u8;
        anyhow::ensure!(!pool_base.is_null(), "Pool base is null");

        // Rewrite tensor->data for all FFN tensors to pool base (temporary valid address)
        let tensor_ptrs = self.tensor_ptrs.lock().unwrap();
        for (name, &ptr) in tensor_ptrs.iter() {
            let role = TensorRole::from_name(name);
            if matches!(
                role,
                TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
            ) && !ptr.is_null()
            {
                unsafe {
                    (*ptr).data = pool_base as *mut c_void;
                }
            }
        }

        unsafe { hypura_sys::hypura_buffer_release_loading_buffer(buffer) };
        self.release_scratch();
        // Phase 8 (max=1 fix): see activate_expert_pool for the rationale.
        self.buffer_base.lock().unwrap().take();
        tracing::info!("Released loading buffer + scratch, FFN pool active");

        Ok(ExpertPool::new(pool_base, pool_size, slot_size))
    }

    /// Get captured tensor pointers (for transfer to PrefetchState).
    pub fn take_tensor_ptrs(&self) -> HashMap<String, *mut hypura_sys::ggml_tensor> {
        std::mem::take(&mut *self.tensor_ptrs.lock().unwrap())
    }
}

impl Drop for HypuraBuftController {
    fn drop(&mut self) {
        self.release_scratch();
        if !self.buft_ptr.is_null() {
            unsafe { hypura_sys::hypura_buft_free(self.buft_ptr) }
        }
    }
}

/// Build `tensor_buft_overrides` patterns from a PlacementPlan.
pub fn build_override_patterns(
    plan: &PlacementPlan,
    gguf: &GgufFile,
    buft_ptr: hypura_sys::ggml_backend_buffer_type_t,
    n_gpu_layers: i32,
) -> (Vec<CString>, Vec<hypura_sys::llama_model_tensor_buft_override>) {
    // Streaming modes: only override tensors explicitly assigned to NVMe.
    // Non-streamed tensors in the same layer stay on Metal.
    // - ExpertStreaming: fused expert tensors on NVMe, attention/norms on Metal
    // - DenseFfnStreaming: FFN (gate/up/down) on NVMe, attention/norms on Metal
    if matches!(
        plan.inference_mode,
        InferenceMode::ExpertStreaming | InferenceMode::DenseFfnStreaming
    ) {
        let mut patterns = Vec::new();
        for t in &gguf.tensors {
            if plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme) {
                let escaped = regex_escape(&t.name);
                patterns.push(format!("^{}$", escaped));
            }
        }

        let c_patterns: Vec<CString> = patterns
            .iter()
            .map(|p| CString::new(p.as_str()).unwrap())
            .collect();

        let mut overrides: Vec<hypura_sys::llama_model_tensor_buft_override> = c_patterns
            .iter()
            .map(|p| hypura_sys::llama_model_tensor_buft_override {
                pattern: p.as_ptr(),
                buft: buft_ptr,
            })
            .collect();

        overrides.push(hypura_sys::llama_model_tensor_buft_override {
            pattern: std::ptr::null(),
            buft: std::ptr::null_mut(),
        });

        return (c_patterns, overrides);
    }

    // Standard mode: override entire non-GPU layers
    let first_non_gpu_layer = if n_gpu_layers > 0 {
        (n_gpu_layers - 1) as u32
    } else {
        0
    };

    let mut layer_counts: HashMap<u32, (usize, usize)> = HashMap::new();

    for t in &gguf.tensors {
        if let Some(layer) = t.layer_index {
            if layer < first_non_gpu_layer {
                continue;
            }
            let entry = layer_counts.entry(layer).or_insert((0, 0));
            entry.1 += 1;
            entry.0 += 1;
        }
    }

    let mut patterns = Vec::new();

    for (layer, (non_gpu, total)) in &layer_counts {
        if *non_gpu == *total && *non_gpu > 0 {
            patterns.push(format!("^blk\\.{}\\.", layer));
        }
    }

    for t in &gguf.tensors {
        if let Some(layer) = t.layer_index {
            if layer < first_non_gpu_layer {
                continue;
            }
            let (non_gpu, total) = layer_counts[&layer];
            if non_gpu < total {
                let escaped = regex_escape(&t.name);
                patterns.push(format!("^{}$", escaped));
            }
        }
    }

    let c_patterns: Vec<CString> = patterns
        .iter()
        .map(|p| CString::new(p.as_str()).unwrap())
        .collect();

    let mut overrides: Vec<hypura_sys::llama_model_tensor_buft_override> = c_patterns
        .iter()
        .map(|p| hypura_sys::llama_model_tensor_buft_override {
            pattern: p.as_ptr(),
            buft: buft_ptr,
        })
        .collect();

    overrides.push(hypura_sys::llama_model_tensor_buft_override {
        pattern: std::ptr::null(),
        buft: std::ptr::null_mut(),
    });

    (c_patterns, overrides)
}

fn regex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'
            | '\\' => {
                out.push('\\');
                out.push(c);
            }
            _ => out.push(c),
        }
    }
    out
}

/// cb_eval callback — tracks layer transitions, intercepts router output,
/// and triggers expert-aware prefetch/release with co-activation predictions.
///
/// Intentionally a `pub extern "C"` with raw pointer arguments: the C
/// signature is imposed by `hypura_sys::ggml_eval_cb_t`. Cannot be
/// marked `unsafe` because llama.cpp registers it via a function pointer
/// expecting the safe `extern "C"` ABI. Clippy's not_unsafe_ptr_arg_deref
/// is a legitimate concern but unactionable here.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn eval_callback(
    tensor: *mut hypura_sys::ggml_tensor,
    ask: bool,
    user_data: *mut c_void,
) -> bool {
    if tensor.is_null() || user_data.is_null() {
        return true;
    }

    let state = unsafe { &*(user_data as *const PrefetchState) };

    if !state.prefetch_enabled.load(Ordering::Relaxed) {
        return true;
    }

    let name = unsafe { CStr::from_ptr((*tensor).name.as_ptr()) };
    let name_str = match name.to_str() {
        Ok(s) => s,
        Err(_) => return true,
    };

    // Router interception — detect ffn_moe_argsort post-compute
    if !ask && name_str.starts_with("ffn_moe_argsort-") {
        if let Some(layer_idx) = parse_layer_from_graph_name(name_str) {
            intercept_router_output(state, tensor, layer_idx);
        }
        return true;
    }

    let layer_idx = match parse_layer_from_graph_name(name_str) {
        Some(l) => l,
        None => match parse_layer_from_name(name_str) {
            Some(l) => l,
            None => return true,
        },
    };

    if !state.layer_regions.contains_key(&layer_idx) {
        return true;
    }

    // Expert-streaming mode: load only selected experts, keep non-expert tensors resident
    if state.expert_streaming.load(Ordering::Relaxed) {
        return eval_callback_expert_streaming(state, layer_idx, ask);
    }

    // Dense FFN-streaming mode: load FFN tensors on demand, attention is GPU-resident
    if state.dense_ffn_streaming.load(Ordering::Relaxed) {
        return eval_callback_dense_ffn_streaming(state, layer_idx, ask);
    }

    if ask {
        state.ensure_layer_loaded(layer_idx);
    } else {
        let prev = state.current_layer.swap(layer_idx as i32, Ordering::Relaxed);
        let prev_layer = prev as u32;

        if prev >= 0 && prev_layer != layer_idx && prev_layer < layer_idx {
            if state.keep_nvme_resident.load(Ordering::Relaxed) {
                // Keep-resident mode: no release, no prefetch
            } else {
                // Streaming mode: release old NVMe layers, prefetch ahead
                if state.nvme_layers.contains(&prev_layer) {
                    state.release_layer(prev_layer);
                }

                // Adaptive prefetch lookahead
                let lookahead_max = state.adaptive_lookahead();
                for lookahead in 2..=lookahead_max {
                    let target = layer_idx + lookahead;
                    if target < state.num_layers && state.nvme_layers.contains(&target) {
                        state.request_prefetch(PrefetchRequest::Layer(target));
                    }
                }

                // Speculative expert prefetch with co-activation predictions
                if state.expert_layouts.contains_key(&layer_idx) {
                    if let Some(experts) =
                        state.selected_experts.lock().unwrap().get(&layer_idx).cloned()
                    {
                        // Record in co-activation matrix
                        state.co_activation.lock().unwrap().record(layer_idx, &experts);

                        // Record cross-layer correlation
                        {
                            let mut prev_exp = state.prev_layer_experts.lock().unwrap();
                            if let Some((prev_l, ref prev_e)) = *prev_exp {
                                state
                                    .co_activation
                                    .lock()
                                    .unwrap()
                                    .record_cross_layer(prev_l, prev_e, &experts);
                            }
                            *prev_exp = Some((layer_idx, experts.clone()));
                        }

                        // Use co-activation to predict next layer's experts
                        let predicted = {
                            let co_act = state.co_activation.lock().unwrap();
                            if co_act.has_data() {
                                co_act.predict_next_layer(layer_idx, &experts, 3)
                            } else {
                                experts.clone() // Fallback: same experts
                            }
                        };

                        // Union predicted + observed, cap at 4
                        let mut prefetch_experts = experts;
                        for p in predicted {
                            if !prefetch_experts.contains(&p) {
                                prefetch_experts.push(p);
                            }
                        }
                        prefetch_experts.truncate(4);

                        let lookahead_window: u32 = std::env::var("HYPURA_EXPERT_LOOKAHEAD")
                            .ok()
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(1)
                            .clamp(1, 8);
                        for lookahead in 1..=lookahead_window {
                            let target = layer_idx + lookahead;
                            if target < state.num_layers
                                && state.nvme_layers.contains(&target)
                                && state.expert_layouts.contains_key(&target)
                                // E4.2: do not waste pool slots on a
                                // layer whose data is permanently
                                // resident — the rewrite_resident_moe_ptrs
                                // path will handle it.
                                && !state.resident_moe_layers.contains(&target)
                            {
                                state.request_prefetch(PrefetchRequest::ExpertSlices {
                                    layer_idx: target,
                                    expert_ids: prefetch_experts.clone(),
                                });
                                if lookahead_window == 1 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    true
}

/// Dense FFN-streaming eval_callback path: load FFN tensors on demand per layer.
fn eval_callback_dense_ffn_streaming(state: &PrefetchState, layer_idx: u32, ask: bool) -> bool {
    let is_resident = state.resident_ffn_layers.contains(&layer_idx);

    if ask {
        // Before computation: load FFN tensors for this layer
        if is_resident {
            // Resident layer: rewrite tensor->data to permanent buffer, zero I/O
            state.rewrite_resident_ffn_ptrs(layer_idx);
        } else if state.dense_ffn_layouts.contains_key(&layer_idx) {
            // Streaming layer: load from NVMe into pool slot
            state.ensure_dense_ffn_loaded(layer_idx);
        }
    } else {
        // After computation: release old layer, prefetch next
        let prev = state
            .current_layer
            .swap(layer_idx as i32, Ordering::Relaxed);

        if prev >= 0 {
            let prev_layer = prev as u32;
            if prev_layer != layer_idx
                && prev_layer < layer_idx
                && !state.resident_ffn_layers.contains(&prev_layer)
                && state.dense_ffn_layouts.contains_key(&prev_layer)
            {
                // Release previous STREAMING layer's pool slots and status
                {
                    let mut pool = state.expert_pool.lock().unwrap();
                    if let Some(pool) = pool.as_mut() {
                        pool.release_layer(prev_layer);
                    }
                }
                let mut status = state.layer_status.lock().unwrap();
                status.insert(prev_layer, LayerStatus::NotLoaded);
            }
        }

        // Prefetch ahead: only submit for streaming (non-resident) layers.
        // Lookahead depth scales with pool size.
        {
            let status = state.layer_status.lock().unwrap();
            let mut to_prefetch = Vec::new();
            let max_lookahead = state.dense_ffn_lookahead;
            for lookahead in 1..=max_lookahead {
                let target = layer_idx + lookahead;
                if target >= state.num_layers {
                    break;
                }
                if state.resident_ffn_layers.contains(&target) {
                    continue;
                }
                if !state.dense_ffn_layouts.contains_key(&target) {
                    continue;
                }
                let s = status.get(&target).copied();
                if s != Some(LayerStatus::Loaded) && s != Some(LayerStatus::Loading) {
                    to_prefetch.push(target);
                }
            }
            drop(status);
            for target in to_prefetch {
                state.prefetch_dense_ffn(target);
            }
        }
    }
    true
}

/// Expert-streaming eval_callback path: load only selected experts on demand.
fn eval_callback_expert_streaming(state: &PrefetchState, layer_idx: u32, ask: bool) -> bool {
    if ask {
        // Before computation: load selected experts for this MoE layer
        if !state.expert_layouts.contains_key(&layer_idx) {
            // Non-MoE layer within the model — data is GPU-resident, nothing to do
            return true;
        }

        // E4.2 Mode 1: resident-MoE short-circuit. When this layer's
        // expert tensors live permanently in `resident_moe_base`, we
        // skip the entire pool allocation + pread dance and just
        // rewrite the tensor->data pointer to the resident region.
        // Per-token: zero I/O, zero pool churn, zero callback latency
        // beyond the pointer rewrite. This is the main path for the
        // 5x decode-gap closure documented in STOCK_BASELINE.md.
        if state.resident_moe_layers.contains(&layer_idx) {
            state.rewrite_resident_moe_ptrs(layer_idx);
            return true;
        }

        // E4.4: when we recently saw a multi-token router output, the
        // current forward pass is also a multi-token batch (prefill).
        // In that case, the predict-load is wasted work — by the time
        // the MoE compute actually runs, intercept_router_output will
        // have updated `selected_experts[L]` with the UNION of this
        // batch's routings (correctness fix), and a subsequent ask=true
        // eval_callback on a post-router tensor will load the actual
        // experts. Skipping the predict-load here avoids loading
        // stale/wrong experts (from the previous batch's router) which
        // gets re-loaded anyway after the router fires.
        //
        // Threshold of `> 1`: covers any multi-token batch. A more
        // conservative threshold (e.g. 64) would re-enable predict-load
        // on short-batch prompts where prediction has higher value;
        // tunable via HYPURA_PREFILL_SKIP_THRESHOLD.
        let last_n_tokens = state.last_router_n_tokens.load(Ordering::Relaxed);
        let skip_threshold: u32 = std::env::var("HYPURA_PREFILL_SKIP_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1);
        let skip_predict = std::env::var("HYPURA_PREFILL_SKIP_PREDICT")
            .map(|v| v == "on" || v == "1" || v == "true")
            .unwrap_or(true) // default on after audit + correctness fix
            && last_n_tokens > skip_threshold;
        if skip_predict {
            // Wait for the post-router ask=true callback (which will see
            // the union via selected_experts[L] thanks to the E4
            // correctness fix in intercept_router_output) to do the
            // real load.
            return true;
        }

        let experts = state
            .selected_experts
            .lock()
            .unwrap()
            .get(&layer_idx)
            .cloned();

        if let Some(expert_ids) = experts {
            state.ensure_experts_loaded(layer_idx, &expert_ids);
        } else {
            // No router output yet — use co-activation prediction or load all
            let predicted = {
                let co_act = state.co_activation.lock().unwrap();
                if co_act.has_data() {
                    co_act.predict_next_layer(layer_idx, &[], state.num_experts_used as usize)
                } else {
                    Vec::new()
                }
            };

            if predicted.is_empty() {
                // True cold start in expert-streaming mode: load all experts
                // into pool slots, not the legacy full-layer buffer path.
                // Calling ensure_layer_loaded() here routes through
                // submit_layer_load(), which targets `buffer_base` and can
                // hit stale/freed loading-buffer pointers after pool
                // activation (A5/ASAN repro).
                let all_experts: Vec<u32> = (0..state.num_experts_total).collect();
                state.ensure_experts_loaded(layer_idx, &all_experts);
            } else {
                state.ensure_experts_loaded(layer_idx, &predicted);
            }
        }
    } else {
        // After computation: advance the 2-layer compute window
        // (Phase 6 — replaces Phase A's per-layer refcount).
        // `current_layer` becomes layer_idx; whatever was current
        // becomes `prev_active_layer`. Both are protected from
        // eviction by allocate_layer's filter.
        let prev = state
            .current_layer
            .swap(layer_idx as i32, Ordering::Relaxed);
        state
            .prev_active_layer
            .store(prev, Ordering::Relaxed);

        if state.expert_layouts.contains_key(&layer_idx) {
            if let Some(experts) = state
                .selected_experts
                .lock()
                .unwrap()
                .get(&layer_idx)
                .cloned()
            {
                state
                    .co_activation
                    .lock()
                    .unwrap()
                    .record(layer_idx, &experts);

                {
                    let mut prev_exp = state.prev_layer_experts.lock().unwrap();
                    if let Some((prev_l, ref prev_e)) = *prev_exp {
                        state
                            .co_activation
                            .lock()
                            .unwrap()
                            .record_cross_layer(prev_l, prev_e, &experts);
                    }
                    *prev_exp = Some((layer_idx, experts.clone()));
                }

                // Predict and prefetch next MoE layer's experts
                let predicted = {
                    let co_act = state.co_activation.lock().unwrap();
                    if co_act.has_data() {
                        co_act.predict_next_layer(layer_idx, &experts, 3)
                    } else {
                        experts.clone()
                    }
                };

                let mut prefetch_experts = experts;
                for p in predicted {
                    if !prefetch_experts.contains(&p) {
                        prefetch_experts.push(p);
                    }
                }
                prefetch_experts.truncate(4);

                // Step 2: deeper lookahead is OPT-IN via
                // HYPURA_EXPERT_LOOKAHEAD. Default 1 matches the
                // pre-sprint behavior (`break` after first hit).
                // Wider windows have to balance two opposing forces:
                //   + more layers prefetched = less synchronous stall
                //   - more prefetch admissions = more eviction churn
                //     when pool slots < lookahead × num_fused_tensors
                // The substrate-wiring sprint measured a regression at
                // default 3 on Mixtral 16 GB because the pool covers
                // only ~12 layers and a 3-layer prefetch generates
                // 3× the admission traffic. Default 1 keeps the
                // upstream-safe behavior; pool-mode prefetch alone
                // (Step 2's primary fix — no longer a no-op) provides
                // the main perf gain even at depth 1.
                let mut actual_lookahead: u32 = 0;
                let lookahead_window: u32 = std::env::var("HYPURA_EXPERT_LOOKAHEAD")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(1)
                    .clamp(1, 8);
                let mut found = false;
                for lookahead in 1..=lookahead_window {
                    let target = layer_idx + lookahead;
                    if target < state.num_layers
                        && state.expert_layouts.contains_key(&target)
                    {
                        state.request_prefetch(PrefetchRequest::ExpertSlices {
                            layer_idx: target,
                            expert_ids: prefetch_experts.clone(),
                        });
                        if !found {
                            actual_lookahead = lookahead;
                            found = true;
                        }
                        // When the env knob is at its default (1), we
                        // act exactly like the old `break` — stop after
                        // the first match. Wider windows fan out.
                        if lookahead_window == 1 {
                            break;
                        }
                    }
                }
                // Phase 1 (#4) — record per-token prefetch lookahead so the
                // StreamingSummary.prefetch_lookahead_actual_mean field
                // populates. Bumps `prefetch_lookahead_actual_sum` +
                // `prefetch_token_samples` only — NOT `prefetch_ops_issued`,
                // because submit_expert_load already accounts for that
                // via the existing wiring (avoid double-counting). Pass
                // ops_issued=0 / ops_wasted=0 here.
                if actual_lookahead > 0 {
                    if let Ok(pool_lock) = state.io_pool.lock() {
                        if let Some(ref pool) = *pool_lock {
                            pool.counters.record_prefetch_token(
                                actual_lookahead,
                                0,
                                0,
                            );
                        }
                    }
                }
            }
        }

        // Reset layer status to NotLoaded so next token can re-load experts.
        // (Expert data may have been evicted by neuron cache LRU.)
        if state.expert_layouts.contains_key(&layer_idx) && prev >= 0 {
            let prev_layer = prev as u32;
            if prev_layer != layer_idx && prev_layer < layer_idx {
                let mut status = state.layer_status.lock().unwrap();
                status.insert(prev_layer, LayerStatus::NotLoaded);
            }
        }
    }

    true
}

/// Read selected expert indices from the `ffn_moe_argsort` tensor.
fn intercept_router_output(
    state: &PrefetchState,
    tensor: *mut hypura_sys::ggml_tensor,
    layer_idx: u32,
) {
    let t = unsafe { &*tensor };

    if t.data.is_null() {
        return;
    }

    if t.type_ != hypura_sys::ggml_type_GGML_TYPE_I32 {
        return;
    }

    let n_experts = t.ne[0] as usize;
    let n_tokens = t.ne[1].max(1) as usize;
    if n_experts == 0 || n_experts > 64 {
        return;
    }

    let k = (state.num_experts_used as usize).min(n_experts);
    if k == 0 {
        return;
    }

    let n_values = match n_experts.checked_mul(n_tokens) {
        Some(v) => v,
        None => return,
    };
    let byte_len = match n_values.checked_mul(std::mem::size_of::<i32>()) {
        Some(v) => v,
        None => return,
    };
    let mut host_data = vec![0_i32; n_values];
    unsafe {
        // Router tensors can be backend-resident (e.g. SYCL buffers).
        // Always copy through ggml backend helpers instead of dereferencing
        // tensor->data directly from the callback thread.
        hypura_sys::ggml_backend_tensor_get(
            t as *const hypura_sys::ggml_tensor,
            host_data.as_mut_ptr() as *mut c_void,
            0,
            byte_len,
        );
    }
    let mut expert_ids = Vec::with_capacity(k * n_tokens);

    // E4 correctness fix: when `n_tokens > 1` (prefill batch), capture the
    // UNION of routed expert IDs across every token in the batch. The
    // ggml MoE dispatch reads expert weights for the union; if we only
    // saved the last token's top-K (the previous behaviour), the next
    // `ask=true` eval_callback would load only that subset and the
    // MoE compute would read stale bytes for unrouted-but-required
    // positions in the pool slot.
    //
    // Side-effect: the saved set is wider than the last-token's top-K,
    // which on next-forward-pass triggers a wider pre-router predict-load.
    // For decode (n_tokens == 1) the union degenerates to the single
    // token's top-K, so the historical behaviour is preserved exactly.
    //
    // The earlier "last token only" comment justified itself by "carrying
    // the full union into the next step causes heavy overfetch" — that
    // concern is about *prefetch lookahead*, not about *current-batch
    // correctness*. Correctness wins.
    // Full audit in phase8_logs/e4_prefill/CORRECTNESS_AUDIT.md.
    for token in 0..n_tokens {
        let row_start = token * n_experts;
        for i in 0..k {
            let id = host_data[row_start + i];
            if id >= 0 && (id as u32) < state.num_experts_total {
                expert_ids.push(id as u32);
            }
        }
    }

    if !expert_ids.is_empty() {
        expert_ids.sort_unstable();
        expert_ids.dedup();
        tracing::trace!(
            "Router intercepted: layer {} experts {:?} (from {} tokens)",
            layer_idx,
            expert_ids,
            n_tokens,
        );
        state
            .selected_experts
            .lock()
            .unwrap()
            .insert(layer_idx, expert_ids);
    }
    // E4.4: record the batch size of this router output so the next
    // forward pass's eval_callback can detect "we're in a prefill
    // batch" and skip the wasted pre-router predict-load.
    state
        .last_router_n_tokens
        .store(n_tokens as u32, Ordering::Relaxed);
}

fn parse_layer_from_name(name: &str) -> Option<u32> {
    if name.starts_with("blk.") {
        let rest = &name[4..];
        if let Some(dot_pos) = rest.find('.') {
            return rest[..dot_pos].parse().ok();
        }
    }
    None
}

fn parse_layer_from_graph_name(name: &str) -> Option<u32> {
    let dash_pos = name.rfind('-')?;
    let suffix = &name[dash_pos + 1..];
    suffix.parse().ok()
}

// C callbacks — signature must match typedef in hypura_buft.h

extern "C" fn on_tensor_loaded_cb(
    rust_ctx: *mut c_void,
    name: *const std::os::raw::c_char,
    offset: usize,
    size: usize,
    buffer_base: *mut c_void,
) {
    if rust_ctx.is_null() || name.is_null() {
        return;
    }
    let controller = unsafe { &*(rust_ctx as *const HypuraBuftController) };
    let name_str = unsafe { CStr::from_ptr(name) }
        .to_str()
        .unwrap_or("")
        .to_string();

    if !name_str.is_empty() {
        controller.tensor_map.lock().unwrap().insert(
            name_str,
            TensorLocation {
                offset_in_buffer: offset,
                size,
                file_offset: 0,
                layer_index: None,
            },
        );
    }

    if !buffer_base.is_null() {
        *controller.buffer_base.lock().unwrap() = NonNull::new(buffer_base as *mut u8);
    }
}

extern "C" fn on_tensor_init_cb(
    rust_ctx: *mut c_void,
    tensor: *mut hypura_sys::ggml_tensor,
    name: *const std::os::raw::c_char,
) {
    if rust_ctx.is_null() || tensor.is_null() || name.is_null() {
        return;
    }
    let controller = unsafe { &*(rust_ctx as *const HypuraBuftController) };
    let name_str = unsafe { CStr::from_ptr(name) }
        .to_str()
        .unwrap_or("")
        .to_string();

    // Capture tensor pointers for pool data-pointer rewriting
    // (fused expert tensors for MoE, FFN tensors for dense models)
    let role = TensorRole::from_name(&name_str);
    if matches!(
        role,
        TensorRole::MoeFusedExperts
            | TensorRole::FfnGate
            | TensorRole::FfnUp
            | TensorRole::FfnDown
    ) {
        controller
            .tensor_ptrs
            .lock()
            .unwrap()
            .insert(name_str, tensor);

        // Dense FFN streaming: redirect FFN tensor->data to scratch buffer so
        // llama.cpp's fread doesn't commit ~22 GB of anonymous mmap pages.
        // on_tensor_loaded already captured the correct buffer offset above.
        if matches!(
            role,
            TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
        ) {
            let scratch = controller.loading_scratch.lock().unwrap();
            if !scratch.is_null() {
                unsafe {
                    (*tensor).data = *scratch as *mut c_void;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_regex_escape() {
        assert_eq!(
            regex_escape("blk.0.attn_q.weight"),
            "blk\\.0\\.attn_q\\.weight"
        );
        assert_eq!(regex_escape("simple"), "simple");
    }

    #[test]
    fn test_parse_layer() {
        assert_eq!(parse_layer_from_name("blk.0.attn_q.weight"), Some(0));
        assert_eq!(parse_layer_from_name("blk.15.ffn_gate.weight"), Some(15));
        assert_eq!(parse_layer_from_name("token_embd.weight"), None);
        assert_eq!(parse_layer_from_name("output.weight"), None);
    }

    #[test]
    fn test_parse_layer_moe_topk() {
        assert_eq!(parse_layer_from_name("blk.5.ffn_moe_topk"), Some(5));
        assert_eq!(parse_layer_from_name("blk.31.ffn_moe_topk"), Some(31));
    }

    // Phase 2 (#5) coalesce_regions tests.

    #[test]
    fn coalesce_merges_contiguous_under_min_block() {
        // 3 contiguous 10-byte regions at offset 100/110/120 →
        // merged into one task because total 30 < min_block=100.
        let input = vec![
            vec![(0, 10, 100)],
            vec![(10, 10, 110)],
            vec![(20, 10, 120)],
        ];
        let out = coalesce_regions(input, 100);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 3);
        let total: usize = out[0].iter().map(|(_, s, _)| s).sum();
        assert_eq!(total, 30);
    }

    #[test]
    fn coalesce_splits_at_non_contiguous() {
        let input = vec![vec![(0, 10, 100), (10, 10, 200)]]; // 100..110, then jump to 200
        let out = coalesce_regions(input, 1000);
        assert_eq!(out.len(), 2, "expected split at the 110→200 gap");
        assert_eq!(out[0].len(), 1);
        assert_eq!(out[1].len(), 1);
    }

    #[test]
    fn coalesce_splits_at_min_block_threshold() {
        // 4 contiguous 30-byte regions; min_block=50 → split after
        // the second (60 bytes >= 50).
        let input: Vec<Vec<(usize, usize, u64)>> = (0u64..4)
            .map(|i| vec![(i as usize * 30, 30, i * 30 + 1_000)])
            .collect();
        let out = coalesce_regions(input, 50);
        // Region 0 + 1 = 60 (>= 50) → first task. Region 2 + 3 = 60 → second.
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 2);
        assert_eq!(out[1].len(), 2);
    }

    #[test]
    fn coalesce_empty_input_returns_empty() {
        let out = coalesce_regions(vec![], 1024);
        assert!(out.is_empty());
    }

    #[test]
    fn coalesce_preserves_sort_invariant() {
        // Even if input is unsorted by file_offset, output should
        // group by contiguity correctly after sorting.
        let input = vec![vec![(0, 10, 200), (10, 10, 100), (20, 10, 110)]];
        let out = coalesce_regions(input, 100);
        // After sorting: 100..110, 110..120, 200..210
        //   100..120 contiguous → 1 task
        //   200..210 separate → another task
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn test_layer_status_transitions() {
        let status = Mutex::new(HashMap::new());
        let notify = Condvar::new();

        assert_eq!(status.lock().unwrap().get(&0), None);

        status.lock().unwrap().insert(0, LayerStatus::Loading);
        assert_eq!(
            status.lock().unwrap().get(&0).copied(),
            Some(LayerStatus::Loading)
        );

        status.lock().unwrap().insert(0, LayerStatus::Loaded);
        notify.notify_all();
        assert_eq!(
            status.lock().unwrap().get(&0).copied(),
            Some(LayerStatus::Loaded)
        );

        status.lock().unwrap().insert(0, LayerStatus::NotLoaded);
        assert_eq!(
            status.lock().unwrap().get(&0).copied(),
            Some(LayerStatus::NotLoaded)
        );
    }
}
