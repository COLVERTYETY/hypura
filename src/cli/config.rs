//! `hypura config {show,set,path}` — inspect and edit the on-disk
//! deviations file. See [`crate::config`] for the layered resolution
//! semantics.

use anyhow::{anyhow, bail};
use hypura::config::{
    FileConfig, FileDeviations, IntelDeviations, KvPinningPolicy, PlacementCostModel,
};

/// `hypura config path` — print where the file lives.
pub fn run_path() -> anyhow::Result<()> {
    println!("{}", FileConfig::default_path().display());
    Ok(())
}

/// `hypura config show` — print the resolved deviation set, annotated
/// with which layer (default / file / env) supplied each value.
pub fn run_show() -> anyhow::Result<()> {
    let path = FileConfig::default_path();
    let file = FileConfig::load(&path)?.unwrap_or_default();
    let resolved = IntelDeviations::resolve();

    println!("Resolved deviations (precedence: defaults < file < env):");
    println!("  config file:           {}", path.display());
    println!(
        "  file exists:           {}",
        if path.exists() { "yes" } else { "no" }
    );
    println!();
    println!(
        "  placement_cost_model:  {:?}    (file: {:?})",
        resolved.placement_cost_model, file.deviations.placement_cost_model
    );
    println!(
        "  iopool_workers:        {:?}    (file: {:?})",
        resolved.iopool_workers, file.deviations.iopool_workers
    );
    println!(
        "  memory_budget_bytes:   {:?}    (file gb: {:?})",
        resolved.memory_budget_bytes, file.deviations.memory_budget_gb
    );
    println!(
        "  kv_pinning_policy:     {:?}    (file: {:?})",
        resolved.kv_pinning_policy, file.deviations.kv_pinning_policy
    );
    println!();
    println!(
        "  has_deviations:        {}",
        resolved.has_deviations()
    );
    Ok(())
}

/// `hypura config set <key> <value>` — write a single key into the
/// file layer, creating `~/.hypura/config.toml` if needed.
pub fn run_set(key: &str, value: &str) -> anyhow::Result<()> {
    let path = FileConfig::default_path();
    let mut cfg = FileConfig::load(&path)?.unwrap_or_default();
    apply_set(&mut cfg.deviations, key, value)?;
    cfg.save(&path)?;
    println!("Updated {}: {key} = {value}", path.display());
    Ok(())
}

fn apply_set(d: &mut FileDeviations, key: &str, value: &str) -> anyhow::Result<()> {
    match key {
        "placement_cost_model" | "deviations.placement_cost_model" => {
            d.placement_cost_model = Some(parse_placement_cost_model(value)?);
        }
        "iopool_workers" | "deviations.iopool_workers" => {
            let n: usize = value
                .parse()
                .map_err(|e| anyhow!("iopool_workers must be a non-negative integer: {e}"))?;
            if n == 0 {
                bail!("iopool_workers must be >= 1");
            }
            d.iopool_workers = Some(n);
        }
        "memory_budget_gb" | "deviations.memory_budget_gb" => {
            let v: f64 = value
                .parse()
                .map_err(|e| anyhow!("memory_budget_gb must be a positive float: {e}"))?;
            if v <= 0.0 {
                bail!("memory_budget_gb must be > 0");
            }
            d.memory_budget_gb = Some(v);
        }
        "kv_pinning_policy" | "deviations.kv_pinning_policy" => {
            d.kv_pinning_policy = Some(parse_kv_pinning(value)?);
        }
        other => bail!(
            "unknown config key {other:?}; known: placement_cost_model, iopool_workers, \
             memory_budget_gb, kv_pinning_policy"
        ),
    }
    Ok(())
}

fn parse_placement_cost_model(v: &str) -> anyhow::Result<PlacementCostModel> {
    Ok(match v.to_ascii_lowercase().as_str() {
        "upstream_apple" | "upstream" | "apple" | "apple_silicon_v1" => {
            PlacementCostModel::UpstreamApple
        }
        "intel_uma" | "intel" | "intel_uma_v1" => PlacementCostModel::IntelUma,
        "auto" => PlacementCostModel::Auto,
        other => bail!(
            "unknown placement_cost_model {other:?}; \
             expected one of: upstream_apple, intel_uma, auto"
        ),
    })
}

fn parse_kv_pinning(v: &str) -> anyhow::Result<KvPinningPolicy> {
    Ok(match v.to_ascii_lowercase().as_str() {
        "upstream_heuristic" | "upstream" | "heuristic" => KvPinningPolicy::UpstreamHeuristic,
        "intel_layerwise" | "layerwise" => KvPinningPolicy::IntelLayerwise,
        other => bail!(
            "unknown kv_pinning_policy {other:?}; \
             expected one of: upstream_heuristic, intel_layerwise"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_set_parses_all_keys() {
        let mut d = FileDeviations::default();
        apply_set(&mut d, "placement_cost_model", "intel_uma").unwrap();
        apply_set(&mut d, "iopool_workers", "4").unwrap();
        apply_set(&mut d, "memory_budget_gb", "16.0").unwrap();
        apply_set(&mut d, "kv_pinning_policy", "intel_layerwise").unwrap();
        assert_eq!(d.placement_cost_model, Some(PlacementCostModel::IntelUma));
        assert_eq!(d.iopool_workers, Some(4));
        assert_eq!(d.memory_budget_gb, Some(16.0));
        assert_eq!(
            d.kv_pinning_policy,
            Some(KvPinningPolicy::IntelLayerwise)
        );
    }

    #[test]
    fn apply_set_rejects_unknown_key() {
        let mut d = FileDeviations::default();
        let err = apply_set(&mut d, "no_such_key", "1").unwrap_err();
        assert!(format!("{err}").contains("unknown config key"));
    }

    #[test]
    fn apply_set_rejects_zero_workers() {
        let mut d = FileDeviations::default();
        assert!(apply_set(&mut d, "iopool_workers", "0").is_err());
    }
}
