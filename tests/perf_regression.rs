//! Performance regression sensor (P5-A2-regression).
//!
//! Loads a baseline snapshot from `phase8_logs/baseline.json` and
//! asserts that the current run's tok/s and streaming counters are
//! within tolerance of the baseline. `#[ignore]` by default because:
//!   1. It requires a real GGUF model + hardware run.
//!   2. The baseline file is produced by `scripts/phase8_baseline.sh`.
//!
//! How to use (at the laptop, after a phase8_logs entry exists):
//!
//!     cp phase8_logs/mixtral_q3_phase4_intel_*.json phase8_logs/baseline.json
//!     git add phase8_logs/baseline.json && git commit -m "perf: pin baseline"
//!     HYPURA_PERF_REGRESSION=1 \
//!         HYPURA_MODEL_MIXTRAL=~/test-models/mixtral.gguf \
//!         cargo test --release --no-default-features --features cpu \
//!         --test perf_regression -- --ignored --nocapture
//!
//! Failure case: tok/s regressed > 15% or pool_hit_rate dropped > 10pp.

use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    let mut p = std::env::current_exe().unwrap();
    p.pop(); // deps
    p.pop(); // debug or release
    p.pop(); // target
    p
}

fn load_baseline_tok_per_sec() -> Option<f64> {
    let path = workspace_root().join("phase8_logs").join("baseline.json");
    let raw = std::fs::read_to_string(&path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    v["hypura"]["tok_per_sec"].as_f64()
}

fn load_baseline_hit_rate() -> Option<f64> {
    let path = workspace_root().join("phase8_logs").join("baseline.json");
    let raw = std::fs::read_to_string(&path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    v["hypura"]["streaming"]["pool_hit_rate"].as_f64()
}

#[test]
#[ignore = "needs HYPURA_PERF_REGRESSION=1 + a committed phase8_logs/baseline.json"]
fn tok_per_sec_within_15pct_of_baseline() {
    if std::env::var("HYPURA_PERF_REGRESSION").is_err() {
        println!("skipping: set HYPURA_PERF_REGRESSION=1 to enable");
        return;
    }

    let baseline_tps = load_baseline_tok_per_sec()
        .expect("phase8_logs/baseline.json missing or malformed");

    // The actual run happens via the bench harness elsewhere; this
    // test reads the most recent phase8_logs entry and compares.
    // Latest is determined by mtime.
    let dir = workspace_root().join("phase8_logs");
    let latest = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .ends_with(".json")
                && e.file_name() != Path::new("baseline.json")
        })
        .max_by_key(|e| {
            e.metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH)
        })
        .expect("no phase8_logs/*.json found; run scripts/phase8_baseline.sh first");

    let raw = std::fs::read_to_string(latest.path()).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let current_tps = v["hypura"]["tok_per_sec"]
        .as_f64()
        .expect("hypura.tok_per_sec missing in latest run");

    let regression = (baseline_tps - current_tps) / baseline_tps;
    assert!(
        regression < 0.15,
        "tok/s regressed {:.1}% vs baseline ({current_tps:.3} vs {baseline_tps:.3})",
        regression * 100.0,
    );
}

#[test]
#[ignore = "needs HYPURA_PERF_REGRESSION=1 + a committed phase8_logs/baseline.json"]
fn pool_hit_rate_within_10pp_of_baseline() {
    if std::env::var("HYPURA_PERF_REGRESSION").is_err() {
        return;
    }

    let baseline = load_baseline_hit_rate()
        .expect("phase8_logs/baseline.json missing or has no streaming.pool_hit_rate");

    let dir = workspace_root().join("phase8_logs");
    let latest = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .ends_with(".json")
                && e.file_name() != Path::new("baseline.json")
        })
        .max_by_key(|e| {
            e.metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH)
        })
        .expect("no phase8_logs/*.json found");

    let raw = std::fs::read_to_string(latest.path()).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let current = v["hypura"]["streaming"]["pool_hit_rate"]
        .as_f64()
        .expect("hypura.streaming.pool_hit_rate missing in latest run");

    let drop = baseline - current;
    assert!(
        drop < 0.10,
        "pool_hit_rate dropped {:.1}pp vs baseline ({current:.3} vs {baseline:.3})",
        drop * 100.0,
    );
}
