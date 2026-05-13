//! Intel-port deviation configuration.
//!
//! The pre-Phase-8 review-incorporation plan committed to a discipline:
//! every Intel-specific deviation from upstream hypura semantics ships
//! behind a runtime flag, with the **upstream-faithful behavior as
//! default**. Each Phase 8 measurement then reports two numbers — one
//! upstream, one deviation — making any perf claim defensible against
//! "you changed N things and it got faster."
//!
//! Construction: [`IntelDeviations::from_env`] is called once at
//! process startup (currently from `main`) and the resulting struct is
//! threaded through to the relevant subsystems.
//!
//! All fields default to `Upstream*` / hypura-original values. The
//! `Intel*` variants are populated as Phase 8 work introduces them; at
//! the point this module lands there are no deviations yet — it's the
//! scaffolding for the discipline, not any actual behavior change.

use std::env;

/// Cost-model variant for the placement solver.
///
/// Hypura's LP solver was designed around Metal residency and Apple
/// Silicon's unified memory bandwidth. The cost terms (NVMe pull cost,
/// KV-on-GPU break-even, expert-pool eviction penalty) are constants
/// tuned for that hardware. On Intel UMA the relative costs differ
/// (e.g. iGPU compute is more expensive vs CPU than Metal-vs-AMX is).
/// Phase 8 may introduce `IntelUma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementCostModel {
    UpstreamApple,
    IntelUma,
}

/// KV-cache placement policy.
///
/// Hypura defaults to a coarse "KV-on-GPU when budget tight, else CPU"
/// heuristic plus optional Q8 auto-quantization. On 28-GB iGPU UMA with
/// long-context Gemma, per-layer pinning may give better cache locality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPinningPolicy {
    UpstreamHeuristic,
    IntelLayerwise,
}

#[derive(Debug, Clone)]
pub struct IntelDeviations {
    pub placement_cost_model: PlacementCostModel,
    /// Optional override for the NVMe IoPool worker count. `None` means
    /// upstream-faithful: `(num_performance_cores / 2).clamp(2, 4)`,
    /// which yields N=4 on M1 Max (10 P-cores) and N=2 on the dev box
    /// Arrow Lake-U (4 P-cores). The NVMe sweep in `findings.md` §5.5.1
    /// confirmed N=2 is the saturation point on this drive; the env var
    /// exists for sweeps and for explicit upstream-N=4 comparison runs.
    /// Override via `HYPURA_IOPOOL_WORKERS=<N>`.
    pub iopool_workers: Option<usize>,
    /// Optional cap on placement-solver RAM. `None` = upstream-faithful
    /// (use full `hw.memory.total_bytes`). Setting `Some(N_bytes)` makes
    /// the solver behave as if the box has at most N bytes of RAM,
    /// which forces models that would otherwise fit FullResident into
    /// ExpertStreaming / DenseFfnStreaming — letting us exercise the
    /// streaming machinery on a 32-GB dev box against models that
    /// would only "need" streaming on a 16-GB-class laptop deployment.
    /// Override via `HYPURA_MEMORY_BUDGET_GB=<float>`.
    pub memory_budget_bytes: Option<u64>,
    pub kv_pinning_policy: KvPinningPolicy,
}

impl Default for IntelDeviations {
    /// All defaults upstream-faithful. Phase 8 deviations override via env.
    fn default() -> Self {
        Self {
            placement_cost_model: PlacementCostModel::UpstreamApple,
            iopool_workers: None,
            memory_budget_bytes: None,
            kv_pinning_policy: KvPinningPolicy::UpstreamHeuristic,
        }
    }
}

impl IntelDeviations {
    /// Load deviations from env vars. Unknown values fall back to
    /// upstream-faithful defaults with a tracing warning.
    ///
    /// Recognized variables:
    /// - `HYPURA_PLACEMENT_MODEL` ∈ {`upstream`, `apple`, `intel_uma`}
    /// - `HYPURA_IOPOOL_WORKERS` = unsigned integer ≥ 1
    /// - `HYPURA_MEMORY_BUDGET_GB` = positive float (RAM cap in GiB)
    /// - `HYPURA_KV_PINNING`   ∈ {`upstream`, `intel_layerwise`}
    pub fn from_env() -> Self {
        let mut cfg = Self::default();

        if let Ok(v) = env::var("HYPURA_PLACEMENT_MODEL") {
            cfg.placement_cost_model = match v.to_ascii_lowercase().as_str() {
                "upstream" | "apple" => PlacementCostModel::UpstreamApple,
                "intel_uma" | "intel-uma" | "intel" => PlacementCostModel::IntelUma,
                other => {
                    tracing::warn!(
                        "HYPURA_PLACEMENT_MODEL={other:?} not recognized; using upstream default"
                    );
                    PlacementCostModel::UpstreamApple
                }
            };
        }

        if let Ok(v) = env::var("HYPURA_IOPOOL_WORKERS") {
            match v.parse::<usize>() {
                Ok(n) if n >= 1 => cfg.iopool_workers = Some(n),
                _ => tracing::warn!(
                    "HYPURA_IOPOOL_WORKERS={v:?} not a positive integer; falling back to upstream-adaptive"
                ),
            }
        }

        if let Ok(v) = env::var("HYPURA_MEMORY_BUDGET_GB") {
            match v.parse::<f64>() {
                Ok(gb) if gb > 0.0 => {
                    cfg.memory_budget_bytes = Some((gb * (1u64 << 30) as f64) as u64);
                }
                _ => tracing::warn!(
                    "HYPURA_MEMORY_BUDGET_GB={v:?} not a positive float; ignoring"
                ),
            }
        }

        if let Ok(v) = env::var("HYPURA_KV_PINNING") {
            cfg.kv_pinning_policy = match v.to_ascii_lowercase().as_str() {
                "upstream" | "heuristic" => KvPinningPolicy::UpstreamHeuristic,
                "intel_layerwise" | "intel-layerwise" | "layerwise" => {
                    KvPinningPolicy::IntelLayerwise
                }
                other => {
                    tracing::warn!(
                        "HYPURA_KV_PINNING={other:?} not recognized; using upstream default"
                    );
                    KvPinningPolicy::UpstreamHeuristic
                }
            };
        }

        cfg
    }

    /// True if any field is set to a non-upstream variant. Used by the
    /// CLI to surface "running with deviations" so it's never silent in
    /// a measurement run.
    pub fn has_deviations(&self) -> bool {
        self.placement_cost_model != PlacementCostModel::UpstreamApple
            || self.iopool_workers.is_some()
            || self.memory_budget_bytes.is_some()
            || self.kv_pinning_policy != KvPinningPolicy::UpstreamHeuristic
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_upstream() {
        let cfg = IntelDeviations::default();
        assert!(!cfg.has_deviations());
        assert_eq!(cfg.placement_cost_model, PlacementCostModel::UpstreamApple);
        assert_eq!(cfg.iopool_workers, None);
        assert_eq!(cfg.kv_pinning_policy, KvPinningPolicy::UpstreamHeuristic);
    }
}
