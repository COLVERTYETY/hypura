//! Determinism gate: run `hypura run --temperature 0` twice on a real
//! GGUF model and assert byte-identical output. Slow + requires a real
//! model file, so `#[ignore]` by default. Run with:
//!
//!     HYPURA_TEST_MODEL=/path/to/model.gguf cargo test --release \
//!         --no-default-features --features cpu \
//!         --test determinism -- --ignored --nocapture
//!
//! SYCL determinism is currently expected to be flaky on Arrow Lake-U
//! (findings.md §5.3 — upstream NaN-PPL bug, garbage-at-high-ngl bug).
//! This test guards the CPU path only.

use std::path::PathBuf;
use std::process::Command;

fn hypura_bin() -> PathBuf {
    let mut p = std::env::current_exe().unwrap();
    // tests live at target/debug/deps/<testname>-<hash>; binary at
    // target/debug/hypura
    p.pop(); // deps
    p.pop(); // debug
    p.push("hypura");
    if !p.exists() {
        panic!(
            "hypura binary not found at {}; build with --bin hypura first",
            p.display()
        );
    }
    p
}

fn run_once(model: &str, prompt: &str) -> String {
    let out = Command::new(hypura_bin())
        .args([
            "run",
            model,
            "--prompt",
            prompt,
            "--max-tokens",
            "16",
            "--temperature",
            "0",
            "--seed",
            "42",
        ])
        .output()
        .expect("hypura run");
    assert!(
        out.status.success(),
        "hypura run failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

#[test]
#[ignore = "requires HYPURA_TEST_MODEL pointing at a real GGUF; slow"]
#[cfg(not(feature = "sycl"))]
fn temperature_zero_is_self_consistent() {
    let model = std::env::var("HYPURA_TEST_MODEL")
        .expect("set HYPURA_TEST_MODEL=/path/to/model.gguf");
    let prompt = "The capital of France is";

    let first = run_once(&model, prompt);
    let second = run_once(&model, prompt);

    assert_eq!(
        first, second,
        "two greedy runs of the same model+prompt produced different output"
    );
}
