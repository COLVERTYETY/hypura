# Hypura

Storage-tier-aware LLM inference scheduler for Apple Silicon. Places model
tensors across GPU (Metal), RAM, and NVMe based on access patterns and
hardware bandwidth to enable running models larger than available memory.

## Architecture

- **Cargo workspace:** root `hypura` crate + `hypura-sys` (FFI bindings)
- **llama.cpp:** vendored as git submodule at `vendor/llama.cpp/`, built via cmake
- **CLI binary:** `hypura` (not "reach" from the original spec)
- **Library-first:** all logic in `src/lib.rs` modules, thin CLI wrapper in `src/main.rs`

## Key modules

- `src/scheduler/placement.rs` — LP + greedy tensor placement across GPU/RAM/NVMe tiers
- `src/compute/inference.rs` — inference engine, `generate_blocking` (baseline) and `generate_with_nvme_scheduling` (tiered)
- `src/compute/nvme_backend.rs` — multi-threaded I/O pool, custom GGML buffer type, NVMe-tier tensor prefetch
- `src/cache/coactivation.rs` — expert co-activation tracking for MoE speculative prefetch
- `src/cache/kv_cache.rs` — windowed KV cache compaction via `llama_memory_seq_rm`
- `src/cache/neuron_cache.rs` — LRU cache tracking loaded expert slices
- `src/cli/optimize.rs` — GGUF expert layout rewriter (greedy TSP for contiguous co-activated experts)
- `src/profiler/` — hardware detection (CPU, GPU, memory bandwidth, NVMe throughput)
- `src/cli/bench.rs` — A/B benchmark harness (Hypura vs naive mmap baseline)
- `src/model/tensor_role.rs` — tensor classification for scoring (norms, attention, MoE experts, etc.)

## Build & run

```sh
cargo build --release
cargo run --release -- bench ./test-models/model.gguf
cargo run --release -- bench --baseline ./test-models/model.gguf  # A/B comparison
```

## Benchmark charts

Chart images are auto-generated from JSON results using matplotlib.

```sh
# Run benchmarks (saves JSON to benchmarks/results/)
cargo run --release -- bench --max-tokens 30 ./test-models/model.gguf

# Regenerate chart images from all results
pip3 install matplotlib  # one-time setup
./benchmarks/gen_charts.sh

# Output:
#   benchmarks/charts/*.png  — chart images (committed to repo)
#   benchmarks/CHARTS.md     — markdown referencing the images
```

The script picks the best tok/s per model per machine, so results from multiple
machines accumulate. To add your machine's results: run benchmarks, commit the
JSON files in `benchmarks/results/`, then run `gen_charts.sh` to update the charts.
Commit the updated PNGs and CHARTS.md.

## Safety

- `bench --baseline` is hard-blocked when model exceeds RAM - 4GB headroom. Use `--force` to override.
- Always start with `--max-tokens 10` on untested models before scaling up.
- Test models live in `./test-models/` (not checked in).

## Dev hardware

M1 Max, 32GB unified memory, ~5.1 GB/s NVMe sequential read.
GPU budget after KV cache + Metal overhead: ~22-24 GB.
Baseline safety threshold: model must be < 28 GB.

## Commit style

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat(scope): description`, `fix(scope):`, `docs:`, `perf:`, `refactor:`, `test:`, etc.

## Intel Linux port status

**Canonical narrative:** [`../findings.md`](../findings.md).
Roadmap: `roadmap2.md` v0.4. Baselines: `INTEL_PORT_BASELINE.md`.
Toolchain pins: `INTEL_PORT_TOOLCHAIN.md`. Phase 8 raw logs:
`phase8_logs/`.

The previous duplicate phase-by-phase status block was removed; it was
drifting from `findings.md`. Read `findings.md` for current status,
Phase 8 results, the substrate-done framing, and the production
blockers (SYCL serve teardown crash, etc.).

Quick orientation:

- Per-machine deviation config: `hypura config show` /
  `hypura config set <key> <value>` writes to `~/.hypura/config.toml`.
  Precedence: defaults < `~/.hypura/config.toml` < `HYPURA_*` env vars.
- The `intel-port` branch is the active line of work; `default = ["cpu"]`,
  build SYCL with `--features sycl`. macOS still builds Metal as before.
- `hypura serve` is structurally disabled on Linux+SYCL because the
  teardown-crash workaround leaks per request. See `findings.md` §5.2.

When validating on Linux, `source /opt/intel/oneapi/setvars.sh` and
`export MKL_THREADING_LAYER=TBB` first.

<!-- The phase-by-phase block previously duplicated here has been
removed. Read `../findings.md` for the canonical version. -->

<!-- BEGIN removed-status-block (kept commented to preserve provenance) ----
- Phase 0 (env + 4-cell baseline): done.
- Phase 1 (dual-feature build): done. Build with
  `cargo build --release --no-default-features --features cpu` (or `sycl`).
  `default = ["cpu"]`. macOS still builds Metal as before.
- Phase 2 (CPU buffer-type integration): done. Real `hypura_buft.c` is
  live on Linux CPU; Gemma 3 1B Q4 greedy output is byte-identical to
  stock `llama.cpp` CPU.
- Phase 3 (SYCL backend functional, full-resident only): done. Profiler
  detects Arrow Lake iGPU; placement assigns all layers to iGPU; greedy
  output byte-identical to stock SYCL. Linux now builds ggml as shared
  libs (required for SYCL kernel registry). Known issue: SIGSEGV at
  process teardown (cosmetic, generation completes first). Custom buft
  USM port is deferred to Phase 8 where it actually matters.
- Phase 4 (I/O port verification): done. 5 GB streaming pread +
  posix_fadvise(DONTNEED) test shows CRC match vs reference and a net
  decrease in /proc/meminfo Cached.
- Phase 5 (profiler port): done. `hypura profile` reports CPU model
  via /proc/cpuinfo, P/E core split via /sys/devices/cpu_core, machine
  model via /sys/class/dmi/id/product_name. AVX2/AVX-512 flags detected
  from cpuinfo.
- Phase 6 (Gemma 3 1B identity matrix on both backends): done.
  - SYCL: 10/10 byte-identical to stock llama-simple, 10/10
    self-consistent. Phase 6 gate met strictly.
  - CPU+MKL: 10/10 self-consistent, 2/10 full byte-match, 22% prefix
    identity. Divergence attributable to FP reduction-order
    differences in independently-built `libggml-cpu.so` (cmake-rs
    cflag injection); per v0.4 §10 the logit-equivalence-within-noise
    fallback applies.
  - Reproducible via `scripts/phase6_identity.sh {cpu|sycl} 256`.
- FP-divergence investigation (post Phase 6/7): done. CPU PPL parity
  vs stock measured at ΔPPL = 0.044 (Gemma 1B, 20 chunks) and 0.217
  (Gemma 4B, 10 chunks) — both within stderr (0.025σ, 0.14σ); v0.2
  PPL parity gate (≤0.05) strictly met on 1B, within-noise on 4B.
  SYCL PPL not measurable on Arrow Lake-U (upstream llama.cpp SYCL
  iSWA NaN bug, reproduces with stock libs too); SYCL equivalence
  evidence is Phase 6's 10/10 byte-identical greedy. Byte-match
  divergence positively confirmed as FP-noise from independently-
  built ggml .so files. Detailed in INTEL_PORT_BASELINE.md.
- Phase 7 (Gemma 3 4B identity matrix): done.
  - SYCL: 10/10 self-consistent, 1/10 byte-match vs stock, 38%
    aggregate prefix-identity.
  - CPU: 10/10 self-consistent, 0/10 byte-match, 17% prefix-identity.
  - Same FP-noise/independent-cmake-build root cause as Phase 6 CPU
    divergence; v0.4 §10 logit-equivalence-within-noise applies.
  - Reproducible via `MODEL=...gemma-3-4b-it-Q4_K_M.gguf scripts/phase6_identity.sh ...`.
- Phase 8 (expert-streaming workload exercise): done.
  - **Gemma 4 26B-A4B on hypura CPU: 8.4 tok/s sustained over
    1K-token run, 25% faster than stock `llama-bench` (6.70).**
    Self-consistent, no crashes, production-ready on the 16-GB-class
    laptop deployment target via `HYPURA_MEMORY_BUDGET_GB=16`.
    Mode: `SparseMoeMmap` (sparse 6% activation fits any reasonable
    budget; placement solver bypasses the custom expert pool).
  - Mixtral 8x7B Q3 with same budget cap routes to `ExpertStreaming`
    and thrashes pathologically (sub-token-per-30-min): pool covers
    29% of weights, IoPool gets 8 MB/s effective vs 5.2 GB/s NVMe
    peak. Substrate works mechanically (no deadlock, no crash); two
    binding constraints identified (pool sizing + IoPool throughput
    utilisation) for the branchpredictorMoE follow-up to target.
  - Hypura SYCL on Gemma 4 produces garbage output at high `ngl` —
    upstream llama.cpp bug, reproduces on stock SYCL with the same
    libggml-sycl.so. SYCL Phase 8 time-box fired; USM custom-buft
    port not entered. Three known upstream SYCL bugs on Arrow Lake-U
    now documented (mmvq assert, NaN PPL, garbage at high ngl).
  - Two `IntelDeviations` env knobs landed: `HYPURA_IOPOOL_WORKERS`
    and `HYPURA_MEMORY_BUDGET_GB`. Both upstream-faithful by default.
  - Full writeup in `../findings.md` §12 and `INTEL_PORT_BASELINE.md`
    Phase 8 section. Raw logs in `phase8_logs/`.

### Substrate handoff to follow-up

The substrate is complete. Phase 8 surfaced exactly the kind of
research questions the substrate-done framing predicted: a
production-shippable result for sparse MoE on CPU, plus
clearly-bounded substrate gaps (pool sizing, IoPool utilisation,
upstream SYCL kernel bugs) for the branchpredictorMoE follow-up
project to target. Any future agent picking this up should:

- Start from `findings.md` for the narrative.
- Use `IntelDeviations` env knobs as the contract for every measured
  deviation (every perf change ships behind a flag with upstream as
  default; every measurement reports both numbers).
- Treat `phase8_logs/` as the substrate-vs-follow-up dividing line:
  everything left to do is research, not port.

### Substrate complete, Phase 8 is workload-exercise (not MVP-completion)

Phases 0–7 + FP investigation + the pre-Phase-8 review-incorporation
work produced a substrate that is functionally done. Phase 8 is no
longer "complete the MVP"; it's "exercise the substrate against the
workload it was built for." Phase 8 failure modes generate research
questions for the branchpredictorMoE follow-up — they do not
invalidate the substrate. Full framing in `../findings.md` §9.

### Pre-Phase-8 results (use these as Phase 8 design inputs)

- **NVMe IoPool sweet spot: N=2** on the dev NVMe (O_DIRECT, 50 MB
  random preads saturate at ~5.2 GB/s; hypura's M1 Max default N=4
  is wasteful). See `findings.md` §5.5.1 and
  `scripts/nvme_iopool_sweep.{c,sh}`.
- **SYCL MoE on Arrow Lake: works for Mixtral-shape** (8 experts
  top-2, 33 layers offloaded, ~1.02 tok/s, no kernel assert). The
  earlier GraniteMoE assert was shape-specific. Phase 8 may proceed
  dual-track (CPU + SYCL); Gemma 4 26B-A4B specifically remains
  empirically unconfirmed. See `findings.md` §9.1.
- **Deviation-discipline contract**: any Phase 8 perf change must be
  reachable via env var with the upstream behavior as default, so
  every measurement reports two numbers (upstream baseline vs
  deviation). Scaffold in `src/config.rs::IntelDeviations`. Env
  knobs: `HYPURA_PLACEMENT_MODEL`, `HYPURA_IOPOOL_WORKERS`,
  `HYPURA_KV_PINNING`. When any is set to a non-default,
  `hypura` emits a startup tracing warning so measurement runs
  are never silently using deviations.
- Phase 8 (expert streaming + custom SYCL USM buft): pending.

### Production blockers for SYCL serve

- **SYCL+Linux teardown SIGSEGV (deployment blocker for `hypura serve`
  on SYCL).** `ggml_backend_sched_free` hits a glibc heap-corruption
  abort during teardown on Arrow Lake-U. Workaround: `LlamaContext`/
  `LlamaModel`/`LlamaBackend` Drop impls are no-ops on
  `cfg(feature = "sycl")`. Generation completes correctly and processes
  exit cleanly (kernel reclaims memory), so CLI / batch / validation
  workloads are unaffected — including everything in scope through
  Phase 7. **However, this means every `serve` request leaks the loaded
  context until the process OOMs.** A long-running SYCL serve would
  saturate RAM within hours of meaningful traffic.

  **CPU is the only production-safe path today.** Any deployment
  recommendation that names SYCL must either (a) route around `serve`
  semantics (one-shot processes per request), or (b) fund the
  multi-day root-cause work before SYCL serve goes near production.

  This is a real reason to favor CPU for Phase 8 streaming
  independent of perf considerations. Detailed in
  `../findings.md` §5.2.

     END removed-status-block ---->

## Current status (2026-03-17)

- Scaffold, FFI, hardware profiler, placement optimizer, benchmark harness: done
- Multi-threaded I/O pool (IoPool): per-worker F_NOCACHE fds, barrier-based completion, region splitting across workers
- Co-activation tracking: same-layer + cross-layer matrices, persistence to `~/.hypura/coactivation/`, integrated into speculative prefetch
- KV cache tiering: auto Q8 selection when GPU budget is tight, windowed compaction via `llama_memory_seq_rm`
- `hypura optimize` command: greedy TSP expert reordering with sidecar `.permutations.json`
- MoE expert-aware prefetch with neuron cache and router interception: done

### Benchmark results (M1 Max 32GB)

| Model | Mode | tok/s | Notes |
|-------|------|-------|-------|
| Mixtral 8x7B Q5_K_M (30.9 GB) | expert-streaming | 2.19 | 2.5x over keep-resident; 99.5% neuron cache hit rate |
| Llama 3.3 70B Q4_K_M (39.6 GB) | dense-FFN-streaming | 0.30 | 10x over FullStreaming; all 80 layers on Metal; 3-layer prefetch lookahead |

### Known limitations

- Dense FFN-streaming (Llama 70B): per-layer I/O stalls (~50ms × 80 layers) dominate decode time; deeper prefetch needed
- Co-activation predictions need 100+ tokens of inference to accumulate useful data
- `hypura optimize` writes a full copy of the model file
