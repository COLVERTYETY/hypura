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
//!
//! Greedy-decode equivalence test vs stock llama-simple:
//!
//!     HYPURA_INTEGRATION_TEST=1 \
//!     HYPURA_TEST_MODEL=/path/to/gemma-3-1b-it-Q4_K_M.gguf \
//!     HYPURA_STOCK_LLAMA_SIMPLE=/path/to/llama-simple \
//!     cargo test --release --no-default-features --features cpu \
//!         --test determinism greedy_decode_matches_stock -- --nocapture
//!
//! To regenerate the stock reference fixture without running the test:
//!
//!     /path/to/llama-simple -m /path/to/model.gguf \
//!         -p "The capital of France is" -n 16 --temp 0 --seed 42 \
//!         > tests/fixtures/gemma1b_greedy_ref.txt 2>/dev/null
//!
//! Then commit `tests/fixtures/gemma1b_greedy_ref.txt` and the
//! `HYPURA_STOCK_LLAMA_SIMPLE` path is no longer required.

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

/// Greedy-decode equivalence test: hypura output must match stock llama-simple
/// (or a pre-committed fixture) token-for-token on a fixed prompt + seed.
///
/// This test closes the correctness loop on the `intercept_router_output`
/// union-fix (findings.md §20.5 / CORRECTNESS_AUDIT.md): that fix is
/// verified by reasoning alone; this test catches any regression where
/// hypura's MoE routing produces different output than stock due to
/// stale expert weights being used in multi-token prefill batches.
///
/// Gate: set `HYPURA_INTEGRATION_TEST=1` to run.  Requires either:
///   A) `HYPURA_STOCK_LLAMA_SIMPLE=/path/to/llama-simple` (live comparison), OR
///   B) pre-committed `tests/fixtures/gemma1b_greedy_ref.txt` (fixture comparison).
///
/// The fixture file must contain the exact stdout of:
///   llama-simple -m <model> -p "The capital of France is" -n 16 --temp 0 --seed 42
#[test]
#[cfg(not(feature = "sycl"))]
fn greedy_decode_matches_stock() {
    if std::env::var("HYPURA_INTEGRATION_TEST").as_deref() != Ok("1") {
        eprintln!("SKIP: greedy_decode_matches_stock requires HYPURA_INTEGRATION_TEST=1");
        return;
    }

    let model = std::env::var("HYPURA_TEST_MODEL")
        .expect("set HYPURA_TEST_MODEL=/path/to/model.gguf");

    const PROMPT: &str = "The capital of France is";
    const MAX_TOKENS: u32 = 16;
    const SEED: u32 = 42;

    let hypura_output = run_once(&model, PROMPT);

    // Determine the stock reference: fixture file takes precedence, then live run.
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gemma1b_greedy_ref.txt");

    let stock_output: String = if fixture_path.exists() {
        std::fs::read_to_string(&fixture_path)
            .expect("failed to read greedy reference fixture")
    } else {
        let stock_bin = std::env::var("HYPURA_STOCK_LLAMA_SIMPLE").unwrap_or_else(|_| {
            panic!(
                "neither tests/fixtures/gemma1b_greedy_ref.txt nor \
                 HYPURA_STOCK_LLAMA_SIMPLE is set; cannot produce stock reference.\n\
                 To generate the fixture:\n  \
                 llama-simple -m {} -p {:?} -n {} --temp 0 --seed {} \\\n  \
                   > tests/fixtures/gemma1b_greedy_ref.txt",
                model, PROMPT, MAX_TOKENS, SEED,
            )
        });

        let out = Command::new(&stock_bin)
            .args([
                "-m", &model,
                "-p", PROMPT,
                "-n", &MAX_TOKENS.to_string(),
                "--temp", "0",
                "--seed", &SEED.to_string(),
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to run stock llama-simple at {stock_bin}: {e}"));
        assert!(
            out.status.success(),
            "stock llama-simple failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        // Persist as fixture so subsequent runs don't need the stock binary.
        if let Some(parent) = fixture_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&fixture_path, &text).ok();
        eprintln!(
            "Stock reference written to {}; commit this file to make \
             future runs fixture-based.",
            fixture_path.display()
        );
        text
    };

    // Extract just the generated tokens from each output.  Both binaries may
    // emit preamble (model load info, timing) on stderr, but stdout should be
    // the prompt continuation.  Strip the prompt prefix that some builds echo
    // back so the comparison is tokens-only.
    let hypura_tokens = strip_prompt_prefix(&hypura_output, PROMPT);
    let stock_tokens = strip_prompt_prefix(&stock_output, PROMPT);

    assert_eq!(
        hypura_tokens, stock_tokens,
        "hypura greedy output diverges from stock llama-simple!\n\
         hypura: {:?}\n\
         stock:  {:?}\n\
         This regression may indicate stale expert weights in multi-token \
         prefill batches (intercept_router_output union-fix; findings.md §20.5).",
        hypura_tokens,
        stock_tokens,
    );

    eprintln!("greedy_decode_matches_stock: PASS ({} chars matched)", hypura_tokens.len());
}

/// Strip a leading echo of `prompt` from binary output if present, then trim
/// surrounding whitespace.  Both hypura and llama-simple sometimes echo the
/// prompt; the comparison only cares about the continuation tokens.
fn strip_prompt_prefix(output: &str, prompt: &str) -> String {
    let trimmed = output.trim();
    if let Some(after) = trimmed.strip_prefix(prompt) {
        after.trim().to_string()
    } else {
        trimmed.to_string()
    }
}
