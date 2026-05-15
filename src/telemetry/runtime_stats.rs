//! Per-model runtime statistics persistence.
//!
//! Closes the open-loop hole identified in the §C audit: the placement
//! solver's `MOE_CACHE_HIT_RATE` constant was 0.965 (PowerInfer-2's
//! reference), but Mixtral at 16 GB sees ~25-50% in practice. Without
//! feedback the LP's NVMe-cost estimate is 30× off, so placement keeps
//! picking modes that perform worse than the alternative.
//!
//! Each successful streaming run snapshots the [`NeuronCache`] hit
//! rate, the ExpertPool admissions/evictions, and the average decode
//! tok/s into `~/.hypura/runtime_stats/<model-stem>.json`. The
//! placement solver then reads this file at start-of-run (via
//! [`crate::scheduler::cost_model::effective_moe_cache_hit_rate`]) and
//! uses the measured rate instead of the static constant.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerLayerStats {
    pub hits: u64,
    pub misses: u64,
}

impl PerLayerStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStats {
    /// Empirical neuron-cache hit rate from the last run, in [0, 1].
    pub moe_cache_hit_rate: f64,
    /// ExpertPool admissions in the last run (for sizing diagnosis).
    pub pool_admissions: u64,
    /// ExpertPool evictions in the last run (ratio admissions/evictions
    /// answers the §D2 sizing-vs-policy question).
    pub pool_evictions: u64,
    /// Measured decode tok/s averaged over the last run.
    pub tok_per_sec: f64,
    /// Unix epoch seconds at which the snapshot was written.
    pub timestamp_secs: u64,
    /// Per-layer hit/miss breakdown (roadmap3 §3). Allows us to see
    /// the *shape* of the hit-rate distribution (uniform vs one bad
    /// layer vs monotone with depth), which is the high-information
    /// signal for deciding between eviction-policy work and cap-
    /// allocation work. Optional for back-compat with old sidecars.
    #[serde(default)]
    pub per_layer: HashMap<u32, PerLayerStats>,
    /// Prompt + generation token counts for the run that produced
    /// these stats. Critical context — a hit rate measured at
    /// `prefill=2, decode=8` is not comparable to one at
    /// `prefill=2048, decode=1024`. Optional for back-compat.
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub generated_tokens: u32,
    /// Memory budget the run was sized for (bytes).
    #[serde(default)]
    pub memory_budget_bytes: u64,
    /// Pool sizing actually used (bytes / slots).
    #[serde(default)]
    pub pool_bytes: u64,
    #[serde(default)]
    pub pool_slots: u32,
}

/// Compute the canonical path for this model's runtime_stats file.
pub fn stats_path(model_path: &Path) -> PathBuf {
    let stem = model_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".into());
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home)
        .join(".hypura")
        .join("runtime_stats")
        .join(format!("{stem}.json"))
}

/// Best-effort load. Returns `None` if the file is missing, malformed,
/// or anything else goes wrong. Callers fall back to the static default.
pub fn load(model_path: &Path) -> Option<RuntimeStats> {
    let path = stats_path(model_path);
    let raw = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Convenience accessor used by the placement cost model.
pub fn load_hit_rate(model_path: &Path) -> Option<f64> {
    load(model_path).map(|s| s.moe_cache_hit_rate)
}

/// Best-effort persist. Errors are logged at `warn` and otherwise
/// ignored — a missing-stats file degrades to "use static constant",
/// which is a correctness-equivalent fallback.
pub fn save(model_path: &Path, stats: &RuntimeStats) {
    let path = stats_path(model_path);
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            tracing::warn!(
                "runtime_stats: failed to create {}: {e}",
                parent.display()
            );
            return;
        }
    }
    let json = match serde_json::to_string_pretty(stats) {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!("runtime_stats: serialize failed: {e}");
            return;
        }
    };
    if let Err(e) = std::fs::write(&path, json) {
        tracing::warn!("runtime_stats: write to {} failed: {e}", path.display());
    } else {
        tracing::info!(
            "runtime_stats: wrote {} (hit_rate={:.3}, admissions={}, evictions={}, tok/s={:.2})",
            path.display(),
            stats.moe_cache_hit_rate,
            stats.pool_admissions,
            stats.pool_evictions,
            stats.tok_per_sec,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn roundtrip_via_disk() {
        let tmp = TempDir::new().unwrap();
        std::env::set_var("HOME", tmp.path());
        let model = tmp.path().join("foo.gguf");
        let stats = RuntimeStats {
            moe_cache_hit_rate: 0.42,
            pool_admissions: 100,
            pool_evictions: 50,
            tok_per_sec: 12.5,
            timestamp_secs: 1234,
            per_layer: HashMap::new(),
            prompt_tokens: 0,
            generated_tokens: 0,
            memory_budget_bytes: 0,
            pool_bytes: 0,
            pool_slots: 0,
        };
        save(&model, &stats);
        let loaded = load(&model).expect("expected loaded stats");
        assert!((loaded.moe_cache_hit_rate - 0.42).abs() < 1e-9);
        assert_eq!(loaded.pool_admissions, 100);
        assert_eq!(loaded.pool_evictions, 50);
        assert!((loaded.tok_per_sec - 12.5).abs() < 1e-9);
    }

    #[test]
    fn missing_file_returns_none() {
        let tmp = TempDir::new().unwrap();
        std::env::set_var("HOME", tmp.path());
        let model = tmp.path().join("does_not_exist.gguf");
        assert!(load(&model).is_none());
        assert!(load_hit_rate(&model).is_none());
    }
}
