//! Per-tier cost model for the placement solver.
//!
//! Hypura's existing LP solver in [`crate::scheduler::placement`] embeds
//! Apple-Silicon-tuned constants (`OS_OVERHEAD = 2 GiB`, Metal-residency
//! biased bandwidth coefficients, etc.). The substrate-plan item F
//! decouples those constants behind a `TierCostModel` trait so a future
//! `IntelUmaV1` impl — calibrated from `hypura profile` + iobench data
//! on the Arrow Lake-U reference machine — can be selected at runtime
//! via the deviation knob.
//!
//! **This file ships the trait + an `IntelUmaV1` stub with placeholder
//! constants.** Calibration (item F2) is deferred to a follow-up session
//! because it requires running `hypura profile` and `hypura iobench` on
//! the actual hardware. The placeholders are conservative ports of the
//! Apple Silicon constants scaled by measured-bandwidth ratios from
//! `findings.md` §2 (NVMe ~5.2 GB/s O_DIRECT N=2, RAM ~26 GB/s) so the
//! `IntelUmaV1` path is non-degenerate even before calibration.
//!
//! Selection: see [`select_cost_model`] which honors the
//! `placement_cost_model` deviation knob including `Auto`.

use crate::config::PlacementCostModel;
use crate::profiler::types::HardwareProfile;
use crate::scheduler::types::StorageTier;

// ─────────────────────────────────────────────────────────────────────
// Cross-cutting placement constants
//
// These four constants were historically defined at the top of
// scheduler::placement and used directly by the LP/greedy/streaming
// branches. They are inputs to the cost model (or hardware-specific
// memory accounting), so they live with the cost model now. The
// IntelUmaV1 calibration in F2 will replace at least OS_OVERHEAD and
// SYNC_OVERHEAD_PER_LAYER_US with measured values for Arrow Lake-U.
// ─────────────────────────────────────────────────────────────────────

/// OS reservation (macOS default). Apple Silicon kernel + WindowServer
/// typically consume 3-4 GB; this is the placement-solver-side cap.
/// `IntelUmaV1::os_overhead_bytes()` returns a different value.
pub const OS_OVERHEAD: u64 = 2 * (1 << 30);

/// GPU runtime overhead reserved for compute buffers + framework
/// overhead. Measured ~362 MiB on M1 Max Metal; rounded up to 1 GiB.
pub const GPU_RUNTIME_OVERHEAD: u64 = 1 << 30;

/// Per-layer CPU-GPU synchronisation cost. Used by `estimator` and by
/// the LP objective. 50µs is the measured M1 Max number; Arrow Lake-U
/// is expected to be similar (PCIe-side) but unmeasured.
pub const SYNC_OVERHEAD_PER_LAYER_US: f64 = 50.0;

/// MoE neuron-cache hit rate, used to discount NVMe pull cost for
/// expert tensors. 96.5% is the PowerInfer-2 reference; the §12
/// finding that Mixtral pool covers 29% means this constant is
/// probably wrong for hypura's actual cache and should be re-fit
/// from `phase8_logs/*.json` once the D2 verdict lands.
///
/// Step 9: this is a fallback. The runtime-feedback path in
/// [`crate::telemetry::runtime_stats`] persists the measured hit rate
/// per model under `~/.hypura/runtime_stats/` and feeds it back as the
/// next session's cache-hit assumption; see `effective_moe_cache_hit_rate`.
pub const MOE_CACHE_HIT_RATE: f64 = 0.965;

/// Resolve the MoE cache hit rate the placement solver should use.
///
/// Priority order:
/// 1. `HYPURA_MOE_CACHE_HIT_RATE` env var (debugging / one-off A/B).
/// 2. The per-model runtime stats file written by previous runs
///    (`~/.hypura/runtime_stats/<model>.json`).
/// 3. The static [`MOE_CACHE_HIT_RATE`] constant (compile-time default).
pub fn effective_moe_cache_hit_rate(model_path_hint: Option<&std::path::Path>) -> f64 {
    if let Ok(v) = std::env::var("HYPURA_MOE_CACHE_HIT_RATE") {
        if let Ok(r) = v.parse::<f64>() {
            if (0.0..=1.0).contains(&r) {
                return r;
            }
        }
    }
    if let Some(path) = model_path_hint {
        if let Some(rate) = crate::telemetry::runtime_stats::load_hit_rate(path) {
            if (0.0..=1.0).contains(&rate) {
                tracing::debug!(
                    "using persisted MoE cache hit rate {rate:.3} from runtime_stats for {}",
                    path.display()
                );
                return rate;
            }
        }
    }
    MOE_CACHE_HIT_RATE
}

/// Per-tier cost terms consumed by the placement solver. Units are
/// nanoseconds for both read and residency-per-token so the LP
/// objective stays in a single dimension.
pub trait TierCostModel: Send + Sync {
    /// Human-readable name for tracing / `hypura inspect` output.
    fn name(&self) -> &'static str;

    /// Cost (ns) of reading `bytes` from `tier` once.
    fn read_cost_ns(&self, bytes: u64, tier: StorageTier) -> u64;

    /// Per-token residency cost (ns) of keeping `bytes` resident on
    /// `tier`. Captures opportunity cost: e.g. GPU bytes block KV
    /// cache headroom, so a non-zero residency cost discourages
    /// over-pinning.
    fn residency_cost_per_token_ns(&self, bytes: u64, tier: StorageTier) -> u64;

    /// OS / runtime reservation (bytes) to subtract from `total_ram`
    /// before solving. The Apple Silicon constant is 2 GiB; Intel
    /// Linux with the iGPU compositor is typically lower.
    fn os_overhead_bytes(&self) -> u64;
}

// ─────────────────────────────────────────────────────────────────────
// AppleSiliconV1 — captures hypura's historical constants
// ─────────────────────────────────────────────────────────────────────

/// The constants hypura shipped for M1 Max / Apple Silicon UMA. Kept as
/// the reference (and current default) until `IntelUmaV1` is calibrated.
pub struct AppleSiliconV1;

impl AppleSiliconV1 {
    /// `findings.md` §2 reference: M1 Max NVMe sequential read ~5.1 GB/s.
    const NVME_BW_BYTES_PER_NS: f64 = 5.1 * (1u64 << 30) as f64 / 1e9;
    /// M1 Max LPDDR5 bandwidth ~400 GB/s peak; conservative effective 100 GB/s.
    const RAM_BW_BYTES_PER_NS: f64 = 100.0 * (1u64 << 30) as f64 / 1e9;
    /// Metal residency target: zero overhead once placed.
    const GPU_BW_BYTES_PER_NS: f64 = 400.0 * (1u64 << 30) as f64 / 1e9;
    // OS_OVERHEAD now lives at module level (above) as the
    // upstream-faithful constant; AppleSiliconV1 returns it from
    // os_overhead_bytes().
}

impl TierCostModel for AppleSiliconV1 {
    fn name(&self) -> &'static str {
        "apple_silicon_v1"
    }

    fn read_cost_ns(&self, bytes: u64, tier: StorageTier) -> u64 {
        let bw = match tier {
            StorageTier::Gpu => Self::GPU_BW_BYTES_PER_NS,
            StorageTier::Ram => Self::RAM_BW_BYTES_PER_NS,
            StorageTier::Nvme => Self::NVME_BW_BYTES_PER_NS,
        };
        (bytes as f64 / bw).round() as u64
    }

    fn residency_cost_per_token_ns(&self, bytes: u64, tier: StorageTier) -> u64 {
        // Apple Silicon UMA: residency cost is dominated by GPU working-set
        // pressure. RAM/NVMe residency is free at LP scale.
        match tier {
            StorageTier::Gpu => bytes / 1024, // ~1 ns per KB held
            StorageTier::Ram | StorageTier::Nvme => 0,
        }
    }

    fn os_overhead_bytes(&self) -> u64 {
        OS_OVERHEAD
    }
}

// ─────────────────────────────────────────────────────────────────────
// IntelUmaV1 — placeholder until F2 calibration lands
// ─────────────────────────────────────────────────────────────────────

/// Intel Arrow Lake-U / Xe-LPG cost model.
///
/// **Calibrated 2026-05-13 from `hypura iobench` on the reference
/// 21R2S3K400 (see findings.md §13.4):**
///
/// - Raw sequential pread (4 MB blocks):       1.97 GB/s
/// - pread + F_NOCACHE (cold):                 1.90 GB/s
/// - Re-read after MADV_FREE (page-cache hit): 6.40 GB/s
/// - Multi-threaded F_NOCACHE (4 threads):     2.70 GB/s
/// - Scattered per-tensor reads (realistic):   1.41 GB/s   ← chosen
/// - LPDDR5X memcpy bandwidth (profile):      26.10 GB/s
///
/// The "scattered per-tensor reads" number is the most representative
/// of actual streaming workload behaviour, so we use that as the cost
/// model's `NVME_BW_BYTES_PER_NS`. Earlier placeholder of 5.2 GB/s
/// was based on a different machine's §5.5.1 sweep and was 3.7× too
/// optimistic for Arrow Lake-U.
///
/// The OS overhead constant is 1 GiB rather than Apple's 2 GiB because
/// the Linux + iGPU compositor footprint on the reference machine is
/// ~1 GB steady-state (profile shows 22 GB available out of 30.8 GB
/// total; the rest is page cache + system services, counted separately
/// by the placement solver).
pub struct IntelUmaV1;

impl IntelUmaV1 {
    /// Calibrated from iobench F (scattered per-tensor reads) on
    /// `21R2S3K400` against a 16 GB Gemma-4 GGUF.
    const NVME_BW_BYTES_PER_NS: f64 = 1.41 * (1u64 << 30) as f64 / 1e9;
    /// Calibrated from `hypura profile` memory.bandwidth_bytes_per_sec
    /// (LPDDR5X memcpy benchmark).
    const RAM_BW_BYTES_PER_NS: f64 = 26.1 * (1u64 << 30) as f64 / 1e9;
    /// Xe-LPG shares the LPDDR5X bus with CPU, so effective bandwidth
    /// cannot exceed RAM BW under contention. The Phase 0 prefill
    /// measurement (358 tok/s SYCL vs 124 tok/s CPU on Gemma 1B,
    /// §4 Phase 0) suggests iGPU compute IS 2.9× faster than CPU on
    /// large-batch matmul, but its bandwidth is RAM-limited. Effective
    /// memory bandwidth for compute = RAM BW.
    const GPU_BW_BYTES_PER_NS: f64 = 26.1 * (1u64 << 30) as f64 / 1e9;
    const OS_OVERHEAD: u64 = 1 << 30;
}

impl TierCostModel for IntelUmaV1 {
    fn name(&self) -> &'static str {
        "intel_uma_v1"
    }

    fn read_cost_ns(&self, bytes: u64, tier: StorageTier) -> u64 {
        let bw = match tier {
            StorageTier::Gpu => Self::GPU_BW_BYTES_PER_NS,
            StorageTier::Ram => Self::RAM_BW_BYTES_PER_NS,
            StorageTier::Nvme => Self::NVME_BW_BYTES_PER_NS,
        };
        (bytes as f64 / bw).round() as u64
    }

    fn residency_cost_per_token_ns(&self, bytes: u64, tier: StorageTier) -> u64 {
        // On UMA the GPU "tier" doesn't have an exclusive bus; the
        // pressure is contention with CPU compute. Treat GPU and RAM
        // residency as equally cheap; NVMe residency is free.
        match tier {
            StorageTier::Gpu | StorageTier::Ram => bytes / 2048,
            StorageTier::Nvme => 0,
        }
    }

    fn os_overhead_bytes(&self) -> u64 {
        Self::OS_OVERHEAD
    }
}

// ─────────────────────────────────────────────────────────────────────
// Selection
// ─────────────────────────────────────────────────────────────────────

/// Resolve the [`PlacementCostModel`] knob (including `Auto`) into a
/// concrete trait object. Used by the placement solver and by
/// `hypura inspect` to surface which model is active.
pub fn select_cost_model(
    knob: PlacementCostModel,
    hw: &HardwareProfile,
) -> Box<dyn TierCostModel> {
    match knob {
        PlacementCostModel::UpstreamApple => Box::new(AppleSiliconV1),
        PlacementCostModel::IntelUma => Box::new(IntelUmaV1),
        PlacementCostModel::Auto => auto_select(hw),
    }
}

/// `Auto` policy: pick by OS + GPU backend enum. Conservative — when
/// in doubt, return the upstream-faithful model.
fn auto_select(hw: &HardwareProfile) -> Box<dyn TierCostModel> {
    use crate::profiler::types::GpuBackend;
    let is_linux = hw.system.os.starts_with("linux");
    let is_intel_gpu = matches!(
        hw.gpu.as_ref().map(|g| &g.backend),
        Some(GpuBackend::Sycl)
    );
    if is_linux && is_intel_gpu {
        Box::new(IntelUmaV1)
    } else {
        Box::new(AppleSiliconV1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiler::types::{
        BandwidthCurve, CpuProfile, GpuBackend, GpuProfile, MemoryProfile, StorageProfile,
        StorageType, SystemInfo,
    };
    use chrono::Utc;

    fn mk_profile(os: &str, backend: GpuBackend) -> HardwareProfile {
        HardwareProfile {
            timestamp: Utc::now(),
            system: SystemInfo {
                os: os.into(),
                arch: "x86_64".into(),
                machine_model: "test".into(),
                total_cores: 8,
            },
            memory: MemoryProfile {
                total_bytes: 32 * (1u64 << 30),
                available_bytes: 28 * (1u64 << 30),
                bandwidth_bytes_per_sec: 26 * (1u64 << 30),
                is_unified: false,
            },
            gpu: Some(GpuProfile {
                name: "test-gpu".into(),
                vram_bytes: 24 * (1u64 << 30),
                bandwidth_bytes_per_sec: 26 * (1u64 << 30),
                fp16_tflops: 4.5,
                backend,
            }),
            storage: vec![StorageProfile {
                device_path: "/dev/nvme0n1".into(),
                mount_point: "/".into(),
                device_type: StorageType::NvmePcie,
                capacity_bytes: 1u64 << 40,
                free_bytes: 1u64 << 39,
                sequential_read: BandwidthCurve {
                    points: vec![],
                    peak_sequential: 5_200_000_000,
                },
                random_read_iops: 100_000,
                pcie_gen: Some(4),
                wear_level: None,
            }],
            cpu: CpuProfile {
                model_name: "test-cpu".into(),
                cores_performance: 4,
                cores_efficiency: 4,
                has_amx: false,
                has_neon: false,
                has_avx512: false,
                has_avx2: true,
                int8_gflops: 600.0,
            },
        }
    }

    #[test]
    fn upstream_apple_constants_match_legacy() {
        let m = AppleSiliconV1;
        assert_eq!(m.os_overhead_bytes(), 2 * (1u64 << 30));
        let mb = 1u64 << 20;
        // 1 MB from NVMe at 5.1 GB/s should take ~183 µs ≈ 183_000 ns
        let cost = m.read_cost_ns(mb, StorageTier::Nvme);
        assert!((180_000..200_000).contains(&cost), "got {cost}");
    }

    #[test]
    fn intel_uma_constants_are_plausible() {
        let m = IntelUmaV1;
        assert_eq!(m.os_overhead_bytes(), 1u64 << 30);
        let mb = 1u64 << 20;
        let cost = m.read_cost_ns(mb, StorageTier::Nvme);
        // 1.41 GB/s ≈ 711 µs / MB (calibrated from iobench scattered reads)
        assert!((650_000..800_000).contains(&cost), "got {cost}");
    }

    #[test]
    fn auto_picks_intel_for_linux_sycl() {
        let hw = mk_profile("linux 24.04", GpuBackend::Sycl);
        let m = select_cost_model(PlacementCostModel::Auto, &hw);
        assert_eq!(m.name(), "intel_uma_v1");
    }

    #[test]
    fn auto_picks_apple_for_macos() {
        let hw = mk_profile("macos 14.0", GpuBackend::Metal);
        let m = select_cost_model(PlacementCostModel::Auto, &hw);
        assert_eq!(m.name(), "apple_silicon_v1");
    }

    #[test]
    fn auto_picks_apple_when_no_gpu_or_cuda_on_linux() {
        let hw = mk_profile("linux 24.04", GpuBackend::Cuda);
        let m = select_cost_model(PlacementCostModel::Auto, &hw);
        assert_eq!(m.name(), "apple_silicon_v1");
    }

    #[test]
    fn explicit_knob_overrides_auto_logic() {
        let hw = mk_profile("macos 14.0", GpuBackend::Metal);
        let m = select_cost_model(PlacementCostModel::IntelUma, &hw);
        assert_eq!(m.name(), "intel_uma_v1");
    }
}
