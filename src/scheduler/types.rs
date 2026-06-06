use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Memory/storage tier for tensor placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageTier {
    /// Metal GPU (fastest, most limited)
    Gpu,
    /// System RAM
    Ram,
    /// NVMe SSD (largest, slowest)
    Nvme,
}

/// User experience classification based on predicted tok/s.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ExperienceTier {
    /// >10 tok/s — real-time chat
    Fast,
    /// 2-10 tok/s — usable for coding, Q&A
    Usable,
    /// <2 tok/s — background tasks only
    Slow,
}

impl ExperienceTier {
    pub fn from_tok_per_sec(tps: f64) -> Self {
        if tps > 10.0 {
            Self::Fast
        } else if tps > 2.0 {
            Self::Usable
        } else {
            Self::Slow
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Fast => "FAST",
            Self::Usable => "USABLE",
            Self::Slow => "SLOW",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::Fast => "suitable for real-time chat",
            Self::Usable => "suitable for coding, Q&A. Not real-time chat.",
            Self::Slow => "background tasks only",
        }
    }
}

/// Inference mode determined by model size, MoE structure, and hardware capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InferenceMode {
    /// All tensors fit in GPU+RAM. No NVMe I/O.
    FullResident,
    /// NVMe spill is small enough to keep loaded after first pass.
    KeepResident,
    /// MoE model: non-expert tensors resident, experts streamed from NVMe on demand.
    ExpertStreaming,
    /// Dense model: attention + norms resident, FFN tensors streamed from NVMe on demand.
    DenseFfnStreaming,
    /// Ultra-sparse MoE: active working set fits in RAM. Use mmap, let OS page cache
    /// handle sparsity. No pool, no eval callback — faster than expert-streaming when
    /// activation ratio is very low (e.g. 512 experts, 10 active = 2%).
    SparseMoeMmap,
    /// Heavy NVMe spill: all NVMe layers streamed, loaded/released per token.
    FullStreaming,
}

/// Complete placement plan for a model on specific hardware.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementPlan {
    pub model_id: String,
    pub hardware_profile_hash: String,
    /// tensor_name → tier
    pub tier_assignments: HashMap<String, StorageTier>,
    pub prefetch_schedule: PrefetchSchedule,
    pub estimated_tok_per_sec: f64,
    pub estimated_time_to_first_token: f64,
    pub kv_cache_plan: KvCachePlan,
    pub experience_tier: ExperienceTier,
    pub inference_mode: InferenceMode,
}

/// Schedule for prefetching tensors from slower tiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchSchedule {
    /// For each layer, which tensors to begin loading during the previous layer's compute.
    pub layer_prefetches: Vec<Vec<PrefetchOp>>,
}

/// A single prefetch operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchOp {
    pub tensor_name: String,
    pub source_tier: StorageTier,
    pub target_tier: StorageTier,
    pub size_bytes: u64,
    /// How many layers ahead this prefetch should start.
    pub lead_time_layers: u32,
}

/// KV cache quantization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvQuantization {
    F16,
    Q8_0,
    Q4_0,
}

impl KvQuantization {
    /// Memory scale factor relative to F16.
    pub fn memory_scale(&self) -> f64 {
        match self {
            Self::F16 => 1.0,
            Self::Q8_0 => 0.53,
            Self::Q4_0 => 0.28,
        }
    }
}

/// Plan for KV cache allocation across tiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCachePlan {
    pub hot_window_tokens: u32,
    pub warm_window_tokens: u32,
    pub hot_tier: StorageTier,
    pub warm_tier: StorageTier,
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    /// Auto-selected KV quantization (None = F16 default).
    pub kv_quantization: Option<KvQuantization>,
}

/// Summary of placement for display.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementSummary {
    pub layers_on_gpu: u32,
    pub layers_in_ram: u32,
    pub layers_on_nvme: u32,
    pub total_gpu_bytes: u64,
    pub total_ram_bytes: u64,
    pub total_nvme_bytes: u64,
}

/// Unified memory budget estimation for Apple Silicon.
///
/// Replaces the inconsistent per-site overhead estimates (1 GB / 2 GB / 2.5 GB)
/// with a single computation based on actual model parameters.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    pub total_ram: u64,
    /// GPU tensor bytes committed in physical memory.
    /// With use_mmap=true: ~60% (demand paging). With use_mmap=false: 100%.
    pub gpu_committed: u64,
    /// KV cache size in bytes (F16 baseline, before quantization).
    pub kv_cache_bytes: u64,
    /// Metal compute buffer overhead (~300 MB measured + framework).
    pub metal_overhead: u64,
    /// OS + page cache reservation.
    pub os_overhead: u64,
    /// Pool buffer size (if any).
    pub pool_bytes: u64,
    /// Resident FFN buffer size (if any).
    pub resident_bytes: u64,
    /// Total committed = gpu + kv + metal + os + pool + resident.
    pub total_committed: u64,
    /// Available for new allocations (total_ram - total_committed).
    pub available: u64,
}

/// Measured Metal compute buffer overhead. The benchmark showed ~273 MB MTL0 +
/// ~33 MB CPU compute = ~306 MB. Round up to 512 MB for safety.
///
/// On Linux + Intel UMA the equivalent (Level Zero / SYCL compute buffers)
/// is smaller in practice (~256 MB observed in phase8 logs) but using the
/// macOS-sized constant on both is a conservative safety margin.
const METAL_COMPUTE_OVERHEAD: u64 = 512 * (1 << 20);

/// OS + page cache reservation on macOS (Apple Silicon). 3 GB historical.
/// Used as a fallback when we cannot consult the cost model (no HardwareProfile
/// in scope). When `compute_with_os_overhead` is called we use the value
/// returned by the active `TierCostModel` instead. The Linux/IntelUmaV1
/// calibration is 1 GB, which was previously double-reserved (2 GB in the
/// placement solver + 3 GB here) — see findings.md §C2 / `cost_model.rs:171`.
#[allow(dead_code)]
const OS_RESERVED_MACOS: u64 = 3 * (1 << 30);

impl MemoryBudget {
    /// Compute memory budget from model and hardware parameters.
    ///
    /// `gpu_tensor_bytes`: total bytes of tensors on Metal GPU.
    /// `use_mmap`: true if Metal uses mmap (60% commit), false if fread (100%).
    /// `num_layers`, `num_kv_heads`, `head_dim`, `context_length`: for KV cache.
    /// `kv_quant`: optional KV quantization (reduces KV cache size).
    pub fn compute(
        total_ram: u64,
        gpu_tensor_bytes: u64,
        use_mmap: bool,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u64,
        context_length: u32,
        kv_quant: Option<KvQuantization>,
    ) -> Self {
        // Resolve OS overhead from the active cost model so the runtime
        // budget tracks the placement-solver budget on the same machine
        // (Step 4). On Linux + IntelUmaV1 this yields 1 GB instead of
        // the historical 3 GB macOS constant, freeing ~2 GB for pool slots.
        // On macOS + AppleSiliconV1 we still get 2 GB (the placement
        // constant) which is below the legacy 3 GB but matches what the
        // solver already reserves; the difference is now only ~1 GB on
        // mac, vs the previous 2+3 = 5 GB of stacked reservation.
        let os_overhead = current_os_overhead_bytes();
        Self::compute_with_os_overhead(
            total_ram,
            gpu_tensor_bytes,
            use_mmap,
            num_layers,
            num_kv_heads,
            head_dim,
            context_length,
            kv_quant,
            os_overhead,
        )
    }

    /// Explicit-overhead variant for tests and call sites that already
    /// resolved the cost model. The runtime budget uses
    /// `current_os_overhead_bytes()` via [`Self::compute`] above; tests
    /// can pin a known value to stay deterministic across hosts.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_os_overhead(
        total_ram: u64,
        gpu_tensor_bytes: u64,
        use_mmap: bool,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u64,
        context_length: u32,
        kv_quant: Option<KvQuantization>,
        os_overhead: u64,
    ) -> Self {
        let gpu_committed = if use_mmap {
            gpu_tensor_bytes * 60 / 100
        } else {
            gpu_tensor_bytes
        };

        // KV cache: 2 (K+V) × layers × kv_heads × head_dim × 2 (FP16) × context
        let kv_raw = 2 * num_layers as u64
            * num_kv_heads as u64
            * head_dim
            * 2
            * context_length as u64;
        let kv_cache_bytes = match kv_quant {
            Some(q) => (kv_raw as f64 * q.memory_scale()) as u64,
            None => kv_raw,
        };

        let total_committed =
            gpu_committed + kv_cache_bytes + METAL_COMPUTE_OVERHEAD + os_overhead;

        let available = total_ram.saturating_sub(total_committed);

        Self {
            total_ram,
            gpu_committed,
            kv_cache_bytes,
            metal_overhead: METAL_COMPUTE_OVERHEAD,
            os_overhead,
            pool_bytes: 0,
            resident_bytes: 0,
            total_committed,
            available,
        }
    }

    /// Update with pool buffer allocation.
    pub fn with_pool(mut self, pool_bytes: u64) -> Self {
        self.pool_bytes = pool_bytes;
        self.total_committed += pool_bytes;
        self.available = self.total_ram.saturating_sub(self.total_committed);
        self
    }

    /// Update with resident buffer allocation.
    pub fn with_resident(mut self, resident_bytes: u64) -> Self {
        self.resident_bytes = resident_bytes;
        self.total_committed += resident_bytes;
        self.available = self.total_ram.saturating_sub(self.total_committed);
        self
    }

    /// Update with resident-MoE buffer allocation.
    ///
    /// Accumulates into `resident_bytes` (additive, unlike `with_resident`
    /// which assigns) so that pool + resident-MoE + resident-FFN bookkeeping
    /// can be chained without one overwriting the other.  Call this after the
    /// actual `activate_resident_moe_capped` allocation has been confirmed so
    /// the final `available` figure is accurate and downstream code (KV reuse,
    /// placement queries) cannot double-book the same memory.
    pub fn with_resident_moe(mut self, resident_bytes: u64) -> Self {
        self.resident_bytes += resident_bytes;
        self.total_committed += resident_bytes;
        self.available = self.total_ram.saturating_sub(self.total_committed);
        self
    }

    /// Compute dynamic pool slot count based on available memory.
    /// Returns a slot count clamped between `min_slots` and `max_slots`.
    ///
    /// Sizing precedence (highest to lowest):
    /// 1. `HYPURA_EXPERT_POOL_BUDGET_GB` (explicit, decouples pool from
    ///    KV/context pressure) — pool sized to fit `pool_budget /
    ///    slot_size` slots, still hard-capped at `safe_available` so
    ///    the system cannot allocate beyond physical RAM.
    /// 2. Default fallback: `slots_from_memory = available × 75% /
    ///    slot_size`. The 25% margin reserves headroom for KV growth,
    ///    scratch buffers, kernel page cache during streaming, and
    ///    loading-buffer transients. Without this margin a Mixtral
    ///    16 GB run sized the pool to ~11.6 GB of a 12.9 GB
    ///    post-overhead budget and immediately drowned in major page
    ///    faults (117 GB of file I/O for 8 tokens).
    ///
    /// `HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER` then widens the upper
    /// clamp by its factor (default 1.0). Both knobs compose; the
    /// memory-derived size always wins as the ceiling.
    pub fn pool_slots(&self, slot_size: u64, min_slots: usize, max_slots: usize) -> usize {
        if slot_size == 0 {
            return min_slots;
        }
        let dev = crate::config::IntelDeviations::resolve();
        let multiplier = dev.expert_pool_slots_multiplier;
        let effective_max = ((max_slots as f32) * multiplier).round() as usize;
        let effective_max = effective_max.max(min_slots);
        let safe_available = self.available * 3 / 4;
        let slots_safe_cap = (safe_available / slot_size) as usize;
        let slots_from_budget = match dev.expert_pool_budget_bytes {
            Some(b) => {
                let from_budget = (b / slot_size) as usize;
                // Honour the user's reservation as a HARD floor that
                // ignores the implicit safety margin (the user has
                // already opted in to spending memory on the pool).
                // Still clip at `available / slot_size` (no margin)
                // so we cannot physically overflow.
                let from_budget_floor =
                    (self.available / slot_size).min(from_budget as u64) as usize;
                from_budget_floor
            }
            None => slots_safe_cap,
        };
        slots_from_budget.clamp(min_slots, effective_max)
    }
}

/// Resolve the OS overhead used by `MemoryBudget::compute`. Tries to
/// pick the value calibrated for the host (Intel UMA = 1 GB, Apple
/// Silicon = 2 GB). When `cost_model::select_cost_model` cannot run
/// (no `HardwareProfile` available here) we fall back to a sensible
/// per-OS default.
fn current_os_overhead_bytes() -> u64 {
    // The cost model trait needs a HardwareProfile to dispatch Auto, and
    // MemoryBudget::compute does not have one. We replicate the Auto
    // logic by hand on the OS string: Linux → IntelUmaV1's 1 GB,
    // macOS → AppleSiliconV1's 2 GB. The placement solver still calls
    // the trait directly (cost_model.rs:198) so both sites agree on
    // value, just resolved differently.
    let knob = crate::config::IntelDeviations::resolve().placement_cost_model;
    match knob {
        crate::config::PlacementCostModel::IntelUma => 1 << 30,
        crate::config::PlacementCostModel::UpstreamApple => 2 * (1 << 30),
        crate::config::PlacementCostModel::Auto => {
            #[cfg(target_os = "macos")]
            {
                2 * (1 << 30)
            }
            #[cfg(target_os = "linux")]
            {
                1 << 30
            }
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            {
                OS_RESERVED_MACOS
            }
        }
    }
}
