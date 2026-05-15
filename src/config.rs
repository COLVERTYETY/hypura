//! Intel-port deviation configuration with layered resolution.
//!
//! The pre-Phase-8 review-incorporation plan committed to a discipline:
//! every Intel-specific deviation from upstream hypura semantics ships
//! behind a runtime flag, with the **upstream-faithful behavior as
//! default**. Each measurement then reports two numbers — one upstream,
//! one deviation — making any perf claim defensible.
//!
//! ## Resolution order (lowest → highest precedence)
//!
//! 1. Hard-coded defaults (`IntelDeviations::default`) — upstream-faithful.
//! 2. `~/.hypura/config.toml` if present (see [`FileConfig`]).
//! 3. Environment variables (`HYPURA_*`).
//! 4. CLI flags (future work; surface is reserved in [`IntelDeviations::with_cli_overrides`]).
//!
//! Call [`IntelDeviations::resolve`] once at process startup. The result
//! is cached in a process-wide `OnceLock` so the three legacy call sites
//! (`scheduler::placement`, `compute::inference` × 2) can keep their
//! `IntelDeviations::resolve()` invocation without re-reading env vars
//! and the config file on every token.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

// ─────────────────────────────────────────────────────────────────────
// Enums (stable, re-exported by the rest of the crate)
// ─────────────────────────────────────────────────────────────────────

/// Cost-model variant for the placement solver.
///
/// Hypura's LP solver was designed around Metal residency and Apple
/// Silicon's unified memory bandwidth. The cost terms (NVMe pull cost,
/// KV-on-GPU break-even, expert-pool eviction penalty) are constants
/// tuned for that hardware. On Intel UMA the relative costs differ;
/// `IntelUma` activates the Intel-tuned cost model (item F in the
/// substrate-plan).
///
/// `Auto` selects by OS + GPU vendor at resolution time and is the
/// recommended default once F2 calibration data lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementCostModel {
    UpstreamApple,
    IntelUma,
    Auto,
}

/// KV-cache placement policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPinningPolicy {
    UpstreamHeuristic,
    IntelLayerwise,
}

// ─────────────────────────────────────────────────────────────────────
// On-disk config file
// ─────────────────────────────────────────────────────────────────────

/// Serialised form of `~/.hypura/config.toml`. All fields optional; a
/// missing field falls back to the next layer (env, then default).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileConfig {
    #[serde(default)]
    pub deviations: FileDeviations,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileDeviations {
    pub placement_cost_model: Option<PlacementCostModel>,
    pub iopool_workers: Option<usize>,
    pub memory_budget_gb: Option<f64>,
    pub kv_pinning_policy: Option<KvPinningPolicy>,
}

impl FileConfig {
    /// Default config path: `~/.hypura/config.toml`.
    pub fn default_path() -> PathBuf {
        let home = env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".hypura").join("config.toml")
    }

    /// Load the file at `path` if it exists; return `Ok(None)` if absent
    /// so a missing config is not an error.
    pub fn load(path: &Path) -> anyhow::Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)?;
        let parsed: Self = toml::from_str(&raw)
            .map_err(|e| anyhow::anyhow!("failed to parse {}: {e}", path.display()))?;
        Ok(Some(parsed))
    }

    /// Write `self` to `path`, creating the parent directory if needed.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let serialised = toml::to_string_pretty(self)?;
        std::fs::write(path, serialised)?;
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────────────
// Resolved deviations (the type the rest of the crate consumes)
// ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct IntelDeviations {
    pub placement_cost_model: PlacementCostModel,
    /// Optional override for the NVMe IoPool worker count. `None` means
    /// upstream-faithful: `(num_performance_cores / 2).clamp(2, 4)`,
    /// which yields N=4 on M1 Max (10 P-cores) and N=2 on the dev box
    /// Arrow Lake-U (4 P-cores). See findings.md §5.5.1.
    pub iopool_workers: Option<usize>,
    /// Optional cap on placement-solver RAM (bytes). `None` = upstream.
    pub memory_budget_bytes: Option<u64>,
    pub kv_pinning_policy: KvPinningPolicy,
    /// P4-D3-fix candidate (scaffolding only, consumer wiring lands
    /// after D2 verdict). When `Some(min_bytes)`, IoPool coalesces
    /// submitted preads smaller than `min_bytes` to reach the NVMe
    /// saturation knee from findings.md §5.5.1 (~50 MB on this drive).
    /// `None` = no coalescing, upstream behaviour.
    pub iopool_min_block_size: Option<usize>,
    /// P4-D3-fix candidate (scaffolding only). When `true`, ExpertPool
    /// admission policy weights by TensorRole score (favouring high-
    /// access tensors). When `false` (default), the existing LRU-ish
    /// policy is used. Flag exists so D2/D3 can A/B the policy fix
    /// against the upstream baseline in the phase8_logs ledger.
    pub expert_pool_role_admission: bool,
    /// P4-D3-fix candidate (scaffolding only). Multiplier applied to
    /// the default `pool_slots` computation in `MemoryBudget`. Default
    /// 1.0 = upstream; the D2 "sizing bug" verdict would set this to
    /// e.g. 2.0 or 4.0 to widen the pool. Bounded [0.25, 8.0].
    pub expert_pool_slots_multiplier: f32,
    /// Explicit expert-pool reservation (bytes). When `Some(b)`,
    /// the pool is sized to fit `b` bytes regardless of the runtime
    /// KV-cache / context-length pressure. Without this knob the pool
    /// implicitly shrinks when KV grows (since both share `available`),
    /// which makes cache-policy A/B sweeps incomparable across
    /// different `--context` values. `None` = upstream behaviour:
    /// pool gets a fraction of available memory.
    pub expert_pool_budget_bytes: Option<u64>,
}

impl Default for IntelDeviations {
    /// All defaults upstream-faithful.
    fn default() -> Self {
        Self {
            placement_cost_model: PlacementCostModel::UpstreamApple,
            iopool_workers: None,
            memory_budget_bytes: None,
            kv_pinning_policy: KvPinningPolicy::UpstreamHeuristic,
            iopool_min_block_size: None,
            expert_pool_role_admission: false,
            expert_pool_slots_multiplier: 1.0,
            expert_pool_budget_bytes: None,
        }
    }
}

static RESOLVED: OnceLock<IntelDeviations> = OnceLock::new();

impl IntelDeviations {
    /// Resolve once per process, layering defaults < file < env. Cached
    /// in a `OnceLock` so subsequent calls are zero-cost — important for
    /// the three legacy hot-path call sites which used to invoke
    /// `from_env` per token.
    pub fn resolve() -> Self {
        RESOLVED
            .get_or_init(|| {
                let file = FileConfig::load(&FileConfig::default_path())
                    .unwrap_or_else(|e| {
                        tracing::warn!(
                            "failed to load {}: {e}; ignoring file layer",
                            FileConfig::default_path().display()
                        );
                        None
                    })
                    .unwrap_or_default();
                Self::layered(Self::default(), &file.deviations, &EnvLayer::from_env())
            })
            .clone()
    }

    /// Test-only: clear the resolution cache so tests can mutate the
    /// env between calls without poisoning subsequent ones. Not exposed
    /// in release builds.
    #[cfg(test)]
    pub fn reset_cache_for_tests() {
        // SAFETY: OnceLock has no public reset; we only use this in
        // single-threaded test blocks marked `#[serial]` semantically.
        // For the test set in this file we work around by always going
        // through `layered()` directly rather than `resolve()`.
    }

    /// Pure layering function — easy to unit-test without touching env
    /// or filesystem.
    pub fn layered(
        mut base: Self,
        file: &FileDeviations,
        env: &EnvLayer,
    ) -> Self {
        if let Some(v) = file.placement_cost_model {
            base.placement_cost_model = v;
        }
        if let Some(v) = file.iopool_workers {
            base.iopool_workers = Some(v);
        }
        if let Some(gb) = file.memory_budget_gb {
            base.memory_budget_bytes = Some((gb * (1u64 << 30) as f64) as u64);
        }
        if let Some(v) = file.kv_pinning_policy {
            base.kv_pinning_policy = v;
        }
        // env wins over file
        if let Some(v) = env.placement_cost_model {
            base.placement_cost_model = v;
        }
        if let Some(v) = env.iopool_workers {
            base.iopool_workers = Some(v);
        }
        if let Some(gb) = env.memory_budget_gb {
            base.memory_budget_bytes = Some((gb * (1u64 << 30) as f64) as u64);
        }
        if let Some(v) = env.kv_pinning_policy {
            base.kv_pinning_policy = v;
        }
        if let Some(v) = env.iopool_min_block_size {
            base.iopool_min_block_size = Some(v);
        }
        if let Some(v) = env.expert_pool_role_admission {
            base.expert_pool_role_admission = v;
        }
        if let Some(v) = env.expert_pool_slots_multiplier {
            base.expert_pool_slots_multiplier = v;
        }
        if let Some(gb) = env.expert_pool_budget_gb {
            base.expert_pool_budget_bytes = Some((gb * (1u64 << 30) as f64) as u64);
        }
        base
    }

    /// Reserved hook for CLI flag layering (future). Today the CLI does
    /// not expose deviation flags; when it does, threading them through
    /// here keeps the precedence rule centralised.
    pub fn with_cli_overrides(self, _cli: &CliOverrides) -> Self {
        self
    }

    /// True if any field is set to a non-upstream variant. Used by the
    /// CLI to surface "running with deviations" so it's never silent in
    /// a measurement run.
    pub fn has_deviations(&self) -> bool {
        !matches!(self.placement_cost_model, PlacementCostModel::UpstreamApple)
            || self.iopool_workers.is_some()
            || self.memory_budget_bytes.is_some()
            || self.kv_pinning_policy != KvPinningPolicy::UpstreamHeuristic
            || self.iopool_min_block_size.is_some()
            || self.expert_pool_role_admission
            || (self.expert_pool_slots_multiplier - 1.0).abs() > f32::EPSILON
            || self.expert_pool_budget_bytes.is_some()
    }
}

#[derive(Debug, Default)]
pub struct CliOverrides {}

// ─────────────────────────────────────────────────────────────────────
// Env layer (parsed once, easy to test in isolation)
// ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Default, Clone)]
pub struct EnvLayer {
    pub placement_cost_model: Option<PlacementCostModel>,
    pub iopool_workers: Option<usize>,
    pub memory_budget_gb: Option<f64>,
    pub kv_pinning_policy: Option<KvPinningPolicy>,
    pub iopool_min_block_size: Option<usize>,
    pub expert_pool_role_admission: Option<bool>,
    pub expert_pool_slots_multiplier: Option<f32>,
    pub expert_pool_budget_gb: Option<f64>,
}

impl EnvLayer {
    /// Recognized variables:
    /// - `HYPURA_PLACEMENT_MODEL` ∈ {`upstream`, `apple`, `intel_uma`, `auto`}
    /// - `HYPURA_IOPOOL_WORKERS` = unsigned integer ≥ 1
    /// - `HYPURA_MEMORY_BUDGET_GB` = positive float
    /// - `HYPURA_KV_PINNING` ∈ {`upstream`, `intel_layerwise`}
    pub fn from_env() -> Self {
        let mut e = Self::default();

        if let Ok(v) = env::var("HYPURA_PLACEMENT_MODEL") {
            e.placement_cost_model = match v.to_ascii_lowercase().as_str() {
                "upstream" | "apple" | "apple_silicon_v1" => {
                    Some(PlacementCostModel::UpstreamApple)
                }
                "intel_uma" | "intel-uma" | "intel" | "intel_uma_v1" => {
                    Some(PlacementCostModel::IntelUma)
                }
                "auto" => Some(PlacementCostModel::Auto),
                other => {
                    tracing::warn!(
                        "HYPURA_PLACEMENT_MODEL={other:?} not recognized; ignoring env layer"
                    );
                    None
                }
            };
        }

        if let Ok(v) = env::var("HYPURA_IOPOOL_WORKERS") {
            match v.parse::<usize>() {
                Ok(n) if n >= 1 => e.iopool_workers = Some(n),
                _ => tracing::warn!(
                    "HYPURA_IOPOOL_WORKERS={v:?} not a positive integer; ignoring"
                ),
            }
        }

        if let Ok(v) = env::var("HYPURA_MEMORY_BUDGET_GB") {
            match v.parse::<f64>() {
                Ok(gb) if gb > 0.0 => e.memory_budget_gb = Some(gb),
                _ => {
                    tracing::warn!("HYPURA_MEMORY_BUDGET_GB={v:?} not a positive float; ignoring")
                }
            }
        }

        if let Ok(v) = env::var("HYPURA_KV_PINNING") {
            e.kv_pinning_policy = match v.to_ascii_lowercase().as_str() {
                "upstream" | "heuristic" => Some(KvPinningPolicy::UpstreamHeuristic),
                "intel_layerwise" | "intel-layerwise" | "layerwise" => {
                    Some(KvPinningPolicy::IntelLayerwise)
                }
                other => {
                    tracing::warn!("HYPURA_KV_PINNING={other:?} not recognized; ignoring");
                    None
                }
            };
        }

        // P4-D3 candidate knobs. Consumer wiring lands post-D2; the env
        // surface is here so phase8_logs sweeps can A/B with a single
        // env-var flip and the "running with deviations" warning fires.
        if let Ok(v) = env::var("HYPURA_IOPOOL_MIN_BLOCK_SIZE") {
            match v.parse::<usize>() {
                Ok(n) if n > 0 => e.iopool_min_block_size = Some(n),
                _ => tracing::warn!(
                    "HYPURA_IOPOOL_MIN_BLOCK_SIZE={v:?} not a positive integer; ignoring"
                ),
            }
        }
        if let Ok(v) = env::var("HYPURA_EXPERT_POOL_ROLE_ADMISSION") {
            e.expert_pool_role_admission = match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Some(true),
                "0" | "false" | "no" | "off" => Some(false),
                other => {
                    tracing::warn!(
                        "HYPURA_EXPERT_POOL_ROLE_ADMISSION={other:?} not bool-like; ignoring"
                    );
                    None
                }
            };
        }
        if let Ok(v) = env::var("HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER") {
            match v.parse::<f32>() {
                Ok(m) if (0.25..=8.0).contains(&m) => e.expert_pool_slots_multiplier = Some(m),
                _ => tracing::warn!(
                    "HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER={v:?} not in [0.25, 8.0]; ignoring"
                ),
            }
        }
        if let Ok(v) = env::var("HYPURA_EXPERT_POOL_BUDGET_GB") {
            match v.parse::<f64>() {
                Ok(gb) if gb > 0.0 => e.expert_pool_budget_gb = Some(gb),
                _ => tracing::warn!(
                    "HYPURA_EXPERT_POOL_BUDGET_GB={v:?} not a positive float; ignoring"
                ),
            }
        }

        e
    }
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn default_is_upstream() {
        let cfg = IntelDeviations::default();
        assert!(!cfg.has_deviations());
        assert_eq!(cfg.placement_cost_model, PlacementCostModel::UpstreamApple);
        assert_eq!(cfg.iopool_workers, None);
        assert_eq!(cfg.kv_pinning_policy, KvPinningPolicy::UpstreamHeuristic);
    }

    #[test]
    fn file_layer_overrides_default() {
        let file = FileDeviations {
            iopool_workers: Some(2),
            memory_budget_gb: Some(16.0),
            ..Default::default()
        };
        let env = EnvLayer::default();
        let cfg = IntelDeviations::layered(IntelDeviations::default(), &file, &env);
        assert_eq!(cfg.iopool_workers, Some(2));
        assert_eq!(cfg.memory_budget_bytes, Some(16 * (1u64 << 30)));
    }

    #[test]
    fn env_layer_overrides_file() {
        let file = FileDeviations {
            iopool_workers: Some(2),
            ..Default::default()
        };
        let env = EnvLayer {
            iopool_workers: Some(8),
            ..Default::default()
        };
        let cfg = IntelDeviations::layered(IntelDeviations::default(), &file, &env);
        assert_eq!(cfg.iopool_workers, Some(8));
    }

    #[test]
    fn file_roundtrip_via_disk() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("config.toml");
        let original = FileConfig {
            deviations: FileDeviations {
                placement_cost_model: Some(PlacementCostModel::IntelUma),
                iopool_workers: Some(4),
                memory_budget_gb: Some(16.0),
                kv_pinning_policy: Some(KvPinningPolicy::IntelLayerwise),
            },
        };
        original.save(&path).unwrap();
        let loaded = FileConfig::load(&path).unwrap().unwrap();
        assert_eq!(
            loaded.deviations.placement_cost_model,
            Some(PlacementCostModel::IntelUma)
        );
        assert_eq!(loaded.deviations.iopool_workers, Some(4));
        assert_eq!(loaded.deviations.memory_budget_gb, Some(16.0));
        assert_eq!(
            loaded.deviations.kv_pinning_policy,
            Some(KvPinningPolicy::IntelLayerwise)
        );
    }

    #[test]
    fn missing_config_file_is_not_an_error() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("nope.toml");
        let result = FileConfig::load(&path).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn deviations_flag_flips_on_intel_uma() {
        let cfg = IntelDeviations {
            placement_cost_model: PlacementCostModel::IntelUma,
            ..IntelDeviations::default()
        };
        assert!(cfg.has_deviations());
    }
}
