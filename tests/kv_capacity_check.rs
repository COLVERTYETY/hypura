//! Integration coverage for the KV-capacity preflight (§15.7).
//!
//! Exercises the actual `hypura bench` CLI: refusal path (exits
//! non-zero with the actionable error) and `--force` override
//! (passes the preflight; runtime may still fail but not via the
//! preflight). Skipped when the release binary isn't built.

use std::path::PathBuf;
use std::process::Command;

mod common;

fn hypura_bin() -> Option<PathBuf> {
    let mut p = std::env::current_exe().ok()?;
    p.pop(); // deps
    p.pop(); // debug or release
    p.push("../release/hypura");
    p.canonicalize().ok().filter(|p| p.exists())
}

/// Use a tiny synthetic GGUF so we don't need a real model on disk.
fn make_fixture_gguf() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = common::write_tiny_gguf(&tmp);
    (tmp, path)
}

#[test]
fn bench_refuses_kv_infeasible_config() {
    let Some(bin) = hypura_bin() else {
        eprintln!("skipping: release binary not built");
        return;
    };
    let (_tmp, model) = make_fixture_gguf();

    let out = Command::new(bin)
        .args([
            "bench",
            "--max-tokens",
            "512",
            "--context",
            "512",
            "--prompt-tokens",
            "256",
            model.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hypura");

    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let combined = format!("{stdout}{stderr}");

    assert!(
        !out.status.success(),
        "expected non-zero exit; got {:?}\nstdout: {stdout}\nstderr: {stderr}",
        out.status,
    );
    assert!(
        combined.contains("KV capacity insufficient"),
        "missing KV error message; combined output:\n{combined}",
    );
    assert!(
        combined.contains(">= 776"),
        "missing min_ctx remediation hint; combined output:\n{combined}",
    );
    assert!(
        combined.contains("<= 248"),
        "missing max_safe_gen remediation hint; combined output:\n{combined}",
    );
    assert!(
        combined.contains("--force"),
        "missing --force escape-hatch hint; combined output:\n{combined}",
    );
}

#[test]
fn bench_force_overrides_preflight() {
    let Some(bin) = hypura_bin() else {
        eprintln!("skipping: release binary not built");
        return;
    };
    let (_tmp, model) = make_fixture_gguf();

    // With --force the preflight emits a tracing warning and continues.
    // The actual run will still fail inside llama_decode because the
    // tiny fixture isn't a runnable model, but the preflight should
    // NOT be the cause of failure.
    let out = Command::new(bin)
        .args([
            "bench",
            "--force",
            "--max-tokens",
            "512",
            "--context",
            "512",
            "--prompt-tokens",
            "256",
            model.to_str().unwrap(),
        ])
        .env("RUST_LOG", "warn")
        .output()
        .expect("spawn hypura");

    let stderr = String::from_utf8_lossy(&out.stderr);
    // With --force, the preflight error should NOT appear as a hard
    // refusal. It MAY appear as a warning string. We just check that
    // the process at least got past preflight (either succeeded or
    // failed for a different reason).
    assert!(
        !stderr.contains("Pass --force to attempt anyway"),
        "preflight refused despite --force; stderr:\n{stderr}",
    );
}
