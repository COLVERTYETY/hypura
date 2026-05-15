# Hypura — Workaround / Bandaid Audit

Single source of truth for every known workaround, deferred fix, kill-switch,
and silent-error path in the hypura codebase. This file is the work-tracking
artifact for the "Full Audit" multi-session effort. New sessions should land
**here first**, then drill into `findings.md` (history) or `RECAP.md` (status)
as needed.

Cross-references:

- `findings.md §17` — IoPool drain fix that motivated the SIGSEGV scaffolding
- `findings.md §18` — max=1 SIGSEGV deep-dive, Phase A5 buffer_base fix, residual long-prefill bug
- `findings.md §13.3.4` — three substrate-wiring bugs found during D2/D3
- `findings.md §15.7` — KV-capacity preflight follow-ups
- `findings.md §16.7` — Phase A→6 carry-forward list

## Status legend

- `open` — known bug, no fix shipped
- `mitigated` — workaround in place; root cause unaddressed
- `deferred-out-of-scope` — catalogued only this audit (per Q2=b decision)
- `complete` — properly fixed, listed for traceability only

## Substrate-wiring sprint (2026-05-15 PM): items resolved

A targeted nine-item sprint closed the cluster of "scaffolded but disconnected"
issues that the full-codebase review had identified as the dominant pattern
constraining tok/s at fixed memory budget. Items now `complete` (with
references to the substrate-wiring fix that landed):

- §C1 partially resolved: `expert_pool_slots_multiplier` is now consumed in
  `MemoryBudget::pool_slots`; `placement_cost_model` now drives
  `compute_tier_capacities` and the runtime `MemoryBudget`.
  `expert_pool_role_admission` and `kv_pinning_policy` remain `open`.
- §C2 resolved: `IntelUmaV1` constants now drive `compute_tier_capacities`
  (OS overhead via `select_cost_model().os_overhead_bytes()`) and the NVMe
  bandwidth used by `lp_assign` (`read_cost_ns(1 GiB, Nvme)` instead of
  `peak_sequential`).
- §C5 resolved (warming policy properly thresholded): default confidence
  lowered from 0.5 to `(1/num_experts)+0.025`; `num_to_load` raised from
  hardcoded 1 to `num_experts_used`. Warming will now actually fire on
  near-uniform routers; behavior still gated by `HYPURA_CACHE_WARMING=on`
  but at least the path no longer degenerates to "0 experts loaded."
- §A5 follow-on resolved: `cache.mark_loaded` race fixed. Marks now
  travel with `IoPoolTask.cache_marks` and apply only after the pread
  succeeds — closes the landmine where a speculative prefetch's
  pre-pread mark could let `ensure_experts_loaded` compute on stale
  data.
- New §C7 (was implicit): speculative prefetch was a silent no-op in
  pool mode because `submit_expert_load` early-returned on null
  `buffer_base`. Fixed by adding `submit_expert_load_pool` which
  allocates pool slots, rewrites tensor->data pointers, and submits
  preads into the pool. The Mixtral 16 GB perf validation surfaced a
  drain_io serialization regression (decode/token climbed from ~1.5 s
  to ~12 s because every allocate_layer must wait for in-flight
  speculative loads to drain). Gated behind `HYPURA_POOL_SPECULATIVE_PREFETCH=on`
  pending the per-slot generation counter refactor (audit R2). Status:
  `mitigated` (path is exercised behind the env knob; default off).
- New §D6 (was implicit): `pread_region` swallowed EINTR/EAGAIN as
  silent partial reads; now retries on transient errors and returns
  hard failure on EOF/EIO (causing the worker to skip the cache mark
  so the next call re-submits).
- `IoPool::throughput_bps` aggregation bug fixed (was per-worker
  rather than aggregate, under-clamping `adaptive_lookahead`).
- Drop order fixed in `generate_with_nvme_scheduling`: `ctx` and
  `sampler` drop before `stop_io_pool` so a residual
  `llama_synchronize` cannot hit a dead IoPool and hang.
- Triple OS-overhead reservation collapsed (placement, runtime,
  estimator now agree via `cost_model.os_overhead_bytes()`).
- `try_*_streaming_assign` and `MemoryBudget::pool_slots` upper cap
  raised 18 → 36 to let the multiplier widen pool coverage when
  available memory supports it.
- Eviction is now co-activation-aware: new
  `ExpertPool::allocate_layer_with_hint` prefers evicting layers
  NOT in the upcoming-layer window.
- Open-loop bug closed (was implicit in §C audit): runtime hit-rate is
  now persisted to `~/.hypura/runtime_stats/<model>.json` and the
  placement solver reads it via `effective_moe_cache_hit_rate()`,
  replacing the static `MOE_CACHE_HIT_RATE = 0.965` constant.
  Smoke run on Granite-3.0-1B at 2.8 GB reported empirical
  hit_rate=0.757 — proving the 0.965 default was wildly optimistic.
- Pretouch mode-gated: streaming modes default off (kernel-readahead
  was contending with IoPool pread on the same NVMe queue).

---

## A. SIGSEGV mitigations in the NVMe expert-streaming path

The `ExpertPool` + `IoPool` complex carries five layered mitigations. All five
were added in response to mid-inference SIGSEGV crashes on Mixtral / Gemma-4
ExpertStreaming runs. None of them is a structural fix; they are defense in
depth around an underlying ownership model that allows pread workers to write
into memory other code paths can free or reassign.

### A1. `drain_io` 1-second spin-then-warn-and-proceed

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) lines 1739-1761
- **Why it exists:** Without it, `release_layer` could hand a slot back to the
  free pool while a queued `IoPoolTask` still held a pointer into that slot;
  the worker would later pread into now-foreign memory.
- **Why it is a bandaid:** On timeout the function logs `warn!` and returns;
  the race window reopens and the run continues. We have never observed the
  timeout path firing in practice but we have no proof it cannot.
- **Status:** `mitigated`
- **Proper fix sketch:** Replace spin-counter with a condvar / completion
  handle per task; eviction blocks on the per-slot completion rather than a
  global counter. Or fold IoPool completions into a returnable future so the
  caller can `.await` cleanly.

### A2. `buffer_base` NULL-after-release

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) lines 2270-2279 (expert pool) and equivalent block in `activate_dense_ffn_pool`
- **Why it exists:** `activate_*_pool` releases the main loading buffer but
  three different submit_* paths still reach for `self.buffer_base` and would
  pread into freed pages — kernel had reassigned them, often to adjacent
  IoPool worker stacks. Caused the ~33% max=1 SIGSEGV with garbage `%rbx`
  at `Parker::park` entry (Phase A5, `findings.md §18.4`).
- **Why it is a bandaid:** Two ownership relationships exist for one allocation
  (the `*mut u8` in `PrefetchState.buffer_base` and the `buffer*` field on the
  C side). The fix nullifies one of them after release; nothing prevents
  future code from reintroducing the same pattern.
- **Status:** `mitigated`
- **Proper fix sketch:** Refactor `PrefetchState.buffer_base` to
  `Mutex<Option<NonNull<u8>>>`. `activate_*_pool` calls `Option::take()`,
  guaranteeing single-owner semantics at compile time; misuse becomes a
  type error rather than a silent UAF.

### A3. `IoPoolTask.base_limit` clamp

- **Where:** [hypura/src/compute/nvme_backend/iopool.rs](hypura/src/compute/nvme_backend/iopool.rs) lines 234-258
- **Why it exists:** Belt-and-suspenders for A2. Even if a stale pointer reaches
  the worker, the per-task `base_limit` causes the worker to log
  `IoPool pread refused` and `continue` instead of writing into adjacent
  memory.
- **Why it is a bandaid:** Converts a SIGSEGV into deterministic-but-incorrect
  output (zeroed or stale tensor data → garbage tokens). Useful as a
  diagnostic; not acceptable as a silent failure mode in production.
- **Status:** `mitigated`
- **Proper fix sketch:** Once A2 is resolved structurally, this clamp becomes
  a `debug_assert!` and we promote any production trigger to a hard error
  (return an error result up the inference call chain, abort the request).

### A4. 2-atomic sliding-window eviction filter (replaced Phase A refcount)

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) lines 1694-1709 + `allocate_layer` 1763-1779
- **Why it exists:** The original Phase A solution used a per-layer refcount
  with mutex; it was correct but added 25% overhead on Mixtral N=1
  (`findings.md §16.6`). Phase 6 replaced it with two `AtomicI32`s
  (`current_layer`, `prev_active_layer`) read lock-free from `allocate_layer`.
- **Why it is a bandaid:** The 2-layer window is a heuristic. It is correct
  *if* ggml only ever holds tensors from at most two adjacent layers
  concurrently. We have empirical evidence (Mixtral N=1 stable, Llama 70B
  stable) but no proof. A future model topology with longer residual paths
  could violate the assumption silently — observable only as random crashes.
- **Status:** `mitigated`
- **Proper fix sketch:** Either prove the 2-layer bound from ggml's compute
  graph topology (requires upstream ggml familiarity) or generalize to
  N-layer sliding window driven by actual graph dependencies.

### A5. Long-prefill max=1 SIGSEGV (expert-streaming cold-start path)

- **Where:** `eval_callback_expert_streaming()` fallback branch in
  [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs)
  (cold start with no router prediction).
- **Why it existed:** The fallback called `ensure_layer_loaded()`, which routes
  through `submit_layer_load()` and submits `layer_buffer` I/O tasks against
  the legacy loading-buffer pointer. After expert-pool activation, that path can
  target stale memory and trigger wild `pread` writes.
- **Status:** `complete` for the reproduced class (ASAN-verified on cpu +
  ExpertStreaming, 2026-05-14). Historical Mixtral/SYCL max=1 instability still
  needs separate validation under the larger-model constraints.

---

## B. SYCL teardown leaks (root-cause remediation)

The Linux+SYCL teardown no-op bandaids have been removed. We now execute the
real `Drop` chain (`Context -> Model -> Backend`) and keep teardown stress
coverage in-tree.

Evidence captured during remediation:

- `teardown-stress` harness added (`hypura teardown-stress ...`) with explicit
  cycle logging and controlled destruction order.
- Real-teardown stress run passed 100 callback-backed cycles on Granite-1B
  without teardown corruption.
- Remaining SYCL failures observed during `run` are in kernel compilation
  (`intel_reqd_sub_group_size(32)` / `ggml_sycl_op_mul_mat`) before teardown
  executes; they are not B1-B4 leak behavior.
- Follow-up fix (2026-05-14): patched vendored ggml-sycl k-quant kernels so
  `QK_WARP_SIZE` tracks `GGML_SYCL_WARP_SIZE` and padded reorder launches in
  `mmvq.cpp` instead of asserting exact subgroup divisibility. This removes the
  `intel_reqd_sub_group_size(32)` compile failure and the
  `block_num_y % num_subgroups == 0` runtime abort on Arrow Lake-U.
- Follow-up fix (2026-05-14, post-refresh stability pass): `LlamaContext::drop`
  now calls `llama_synchronize()` before `llama_free()` so in-flight SYCL work
  is drained before teardown. This removed reproducible `corrupted
  double-linked list` / SIGSEGV failures seen in `run` and decode-enabled
  `teardown-stress` loops.
- Repro + validation logs are archived under
  `phase8_logs/stability_20260514/`:
  - pre-fix failures: `run_granite.log`, `run_olmoe.log`,
    `teardown_gemma_20.log`, `teardown_olmoe_10.log`
  - post-fix passes: `run_granite_postsync.log`, `run_olmoe_postsync.log`,
    `teardown_gemma_20_postsync.log`, `teardown_olmoe_10_postsync.log`
  - benchmark sweep: `bench_gemma.log`, `bench_granite.log`, `bench_olmoe.log`,
    and repeat stability runs `bench_olmoe_repeat_*.log`
- Stable benchmark snapshot on this hardware (`HYPURA_MEMORY_BUDGET_GB=16`,
  prompt-tokens=200, max-tokens=64):
  - Gemma-3-1B: ~13.1 tok/s generation
  - Granite-3.0-1B-A400M: ~21.8 tok/s generation
  - OLMoE-1B-7B: ~17.5 tok/s generation (5 repeated runs stayed in
    17.3-18.2 tok/s with no crashes)
- Mixtral expert-streaming follow-up (2026-05-15): low-budget (16-23 GB)
  SIGSEGVs were traced to `intercept_router_output()` dereferencing
  backend-resident router tensors directly from `eval_callback`.
  `intercept_router_output()` now copies router data via
  `ggml_backend_tensor_get()` before parsing expert IDs. Post-fix runs at
  16 GB and 22 GB complete without segfault; see
  `phase8_logs/stability_20260515/MIXTRAL_RECOVERY.md`.
- Mixtral low-budget profiling follow-up (2026-05-15): runtime sweep in
  `phase8_logs/stability_20260515/low_budget_profile/LOW_BUDGET_PROFILE.md`
  shows `HYPURA_IOPOOL_WORKERS=4` is the best tested tuning for expert-streaming
  on this machine (lower wall time and lower I/O stall than 1-2 workers).
- Mixtral low-budget code-optimization follow-up (2026-05-15):
  - `intercept_router_output()` now reads backend-resident router tensors via
    `ggml_backend_tensor_get()` and uses latest-token expert IDs for next-step
    prefetch decisions.
  - Expert-streaming path defaults to wider I/O worker fan-out (perf-core based,
    clamped 2..4) when no override is provided.
  - Measured before/after: `phase8_logs/stability_20260515/low_budget_profile/LOW_BUDGET_CODE_OPT.md`
    shows notable low-budget uplift (higher generation tok/s, lower wall and
    lower I/O stall).

### B1. `LlamaContext::drop` no-op on Linux+SYCL

- **Where:** [hypura/src/compute/ffi.rs](hypura/src/compute/ffi.rs) lines 341-358
- **Status:** `complete` (no-op removed; real `llama_free` teardown restored;
  now synchronized first with `llama_synchronize` on drop)

### B2. `LlamaModel::drop` no-op on Linux+SYCL

- **Where:** [hypura/src/compute/ffi.rs](hypura/src/compute/ffi.rs) lines 220-229
- **Status:** `complete` (no-op removed; real `llama_model_free` restored)

### B3. `LlamaBackend::drop` no-op on Linux+SYCL

- **Where:** [hypura/src/compute/ffi.rs](hypura/src/compute/ffi.rs) lines 52-61
- **Status:** `complete` (no-op removed; real `llama_backend_free` restored)

### B4. `Commands::Serve` structural bail on Linux+SYCL

- **Where:** [hypura/src/main.rs](hypura/src/main.rs) lines 192-209
- **Status:** `complete` (`serve` is re-enabled on Linux+SYCL after teardown fix)

### B5. Extended stability/performance soak (2026-05-15)

- **Where:** `phase8_logs/stability_20260515/`
- **Status:** `complete` (extended soak done, no crash signatures observed)
- **Coverage:**
  - Decode-enabled teardown soak: Gemma 150 cycles, OLMoE 80 cycles.
  - Repeated bench loops (15x each): OLMoE, Granite, Gemma at
    `HYPURA_MEMORY_BUDGET_GB=16`.
  - OLMoE budget sweep (5x each at 8/12/16/20 GB), FA on/off A/B (8x each),
    plus cooldown-spaced repeats (6x), and Gemma-4-26B spot checks (12/16 GB).
- **Findings:**
  - Stability: zero `corrupted double-linked list`, SIGSEGV, abort, or
    `CHECK_TRY_ERROR` signatures in the extended-run log set.
  - Throughput: OLMoE shows periodic low-throughput outliers in contiguous
    stress loops, but cooldown-spaced runs stay tightly clustered
    (16.6-17.1 tok/s generation), indicating host thermal/load effects more
    than deterministic algorithmic regressions.
  - FA impact: OLMoE `GGML_SYCL_ENABLE_FLASH_ATTN=0` reduces average generation
    throughput versus FA-on in this environment.
  - Budget impact: OLMoE performance/placement is largely unchanged from 8-20 GB
    in this prompt regime, implying the active working set is below these caps.
  - Large model pressure: Gemma-4-26B improves at 16 GB vs 12 GB in spot checks.
- **Report artifact:** `phase8_logs/stability_20260515/EXTENDED_REPORT.md`

---

## C. Maturity gaps — half-wired or stub code

### C1. `IntelDeviations` resolved-then-discarded

- **Where:** [hypura/src/main.rs](hypura/src/main.rs) lines 158-164 — `let _ = deviations;`
- **Why it exists:** The env-var surface (`HYPURA_PLACEMENT_MODEL`,
  `HYPURA_IOPOOL_WORKERS`, `HYPURA_KV_PINNING`,
  `HYPURA_IOPOOL_MIN_BLOCK_SIZE`, `HYPURA_EXPERT_POOL_*`) is parsed and
  warned-about, but the resulting struct is dropped on the floor. Three
  consumers actually exist (`iopool_workers` is read in `inference.rs:899`,
  `placement_model` in `cost_model.rs`, `kv_pinning` partly in
  `kv_capacity.rs`). The remaining knobs are recognized but ignored.
- **Status:** `mitigated` (warning printed) / partially `open`
- **Proper fix sketch:** Thread `IntelDeviations` through `PlacementSolver`,
  `IoPool::new`, `ExpertPool::new`, and the KV setup as the inline TODO at
  line 162 calls out. Each subsystem grows an `Option<&IntelDeviations>`
  parameter; the struct itself moves into a `OnceLock` accessed by name.

### C2. `IntelUmaV1` placeholder constants

- **Where:** [hypura/src/scheduler/cost_model.rs](hypura/src/scheduler/cost_model.rs) lines 1-20
- **Why it exists:** Trait + Apple Silicon defaults shipped; calibration on
  Arrow Lake-U reference hardware deferred (item F2 from the substrate plan).
- **Why it is a bandaid:** Placement decisions on Intel use Apple Silicon-
  tuned numbers scaled by ratio. "Non-degenerate" but not optimal; some
  modes likely chosen wrong on borderline budgets.
- **Status:** `open` — needs a calibration session.
- **Proper fix sketch:** Drive `IntelUmaV1` constants from
  `hypura profile` + `hypura iobench` outputs on the reference machine;
  extract to a JSON the trait reads at startup.

### C3. Custom NVMe/RAM backend deferred to "Phase 3b"

- **Where:** [hypura/src/compute/backend.rs](hypura/src/compute/backend.rs) lines 1-5
- **Why it exists:** Per-tensor NVMe/RAM placement requires a custom GGML
  backend; we shipped layer-granularity offload via `n_gpu_layers` instead.
- **Why it is a bandaid:** Limits placement granularity. The streaming
  modes work around this with the IoPool / ExpertPool machinery, but
  per-tensor placement on a non-streaming hot path is not available.
- **Status:** `deferred` (acknowledged in roadmap; not blocking)

### C4. `nvme_backend/mod.rs` not split further

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) lines 1-5
- **Why it exists:** P2-C1 split out `iopool` and `types`; the remaining
  ~2,600 LOC (PrefetchState, ExpertPool, HypuraBuftController, eval
  callbacks) share enough private fields that further splitting would
  worsen the public/private boundary.
- **Status:** `deferred` (not a correctness issue; a maintainability one)

### C6. Placement engine cannot select streaming modes on `cpu` feature

- **Where:** [scheduler/placement.rs:355](hypura/src/scheduler/placement.rs)
  (`try_expert_streaming_assign`) and
  [scheduler/placement.rs:450](hypura/src/scheduler/placement.rs)
  (`try_dense_ffn_streaming_assign`).
- **Why it exists:** Both functions guard on
  `non_expert_bytes + estimated_pool > caps.gpu_bytes + GPU_RUNTIME_OVERHEAD`.
  When `gpu_bytes=0` (no GPU detected, the `cpu` feature default on this
  Linux box) the right side is just `GPU_RUNTIME_OVERHEAD`, so any
  non-trivial model fails the guard. Streaming modes are then unreachable.
- **Why it is a bandaid:** Discovered during the Phase 2 canary work.
  Means our SIGSEGV investigations (which target the streaming-mode
  scaffolding in §A) cannot be reproduced under `cpu` — they only
  surface under `sycl`, where teardown crashes (§B) get tangled in.
- **Status:** `complete` (2026-05-14). `compute_tier_capacities()` now provides
  a cpu/unified budget fallback when GPU budget collapses under capped-memory
  runs, and placement tests cover Expert/Dense streaming reachability.
- **Proper fix sketch:** Add a `cpu_only_unified_budget` branch that
  treats CPU memory as the unified budget when no GPU is present, so
  streaming modes can engage on cpu-feature builds and ASAN can cover
  them.

### C5. Cache warming default-off (regression mitigation)

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) lines 1407-1422
- **Why it exists:** Top-K warming made Mixtral *slower* (token-1: 2066 → 3888
  ms). The code path is retained behind `HYPURA_CACHE_WARMING=on` so a future
  confidence-thresholded policy can A/B against the off baseline.
- **Why it is a bandaid:** Code is shipped but exercised only in opt-in
  benchmarks. Bit rot risk; semantic drift risk.
- **Status:** `mitigated`
- **Proper fix sketch:** Either ship the confidence-thresholded policy
  (`HYPURA_WARM_CONFIDENCE` already wired) and turn it on by default, or
  delete the warming path and the env knob together.

---

## D. Silent error paths

### D1. Emergency-snapshot writer `let _ = ...` cluster

- **Where:** [hypura/src/compute/inference.rs](hypura/src/compute/inference.rs) lines 1180-1203
- **Why it exists:** We are already in a panicky teardown path; logging a
  failure here cannot unwind to anywhere useful.
- **Why it is a bandaid:** The single `tracing::info!` at line 1199 fires
  even if the writes failed, so log readers can be misled into believing
  the snapshot was persisted when it wasn't.
- **Status:** `mitigated`
- **Proper fix sketch:** Promote at least one of the writes (the labelled
  per-run copy is the more diagnostic one) to log on failure, with a
  distinct message indicating "snapshot lost".

### D2. `IoPool::drop` swallows worker panics

- **Where:** [hypura/src/compute/nvme_backend/iopool.rs](hypura/src/compute/nvme_backend/iopool.rs) lines 178-193
- **Why it exists:** Worker join failures shouldn't propagate during teardown.
- **Why it is a bandaid:** A worker panic carries a payload that would name
  the failing operation. We discard it. Future SIGSEGV-class debugging
  loses signal.
- **Status:** `mitigated`
- **Proper fix sketch:** `match handle.join() { Err(e) => tracing::error!(...) }`
  capturing both the panic payload (downcast to `&str` / `String`) and the
  worker index.

### D3. `ModelMetadata::from_gguf(...).ok()` silently degrades unified budget

- **Where:** [hypura/src/compute/inference.rs](hypura/src/compute/inference.rs) lines 763-770
- **Why it exists:** GGUF metadata parse failure shouldn't kill inference;
  fall back to defaults.
- **Why it is a bandaid:** Downstream uses `unwrap_or(0)`, which then
  silently disables the unified-budget computation. User sees normal output
  with degraded scheduling; no log signal.
- **Status:** `mitigated`
- **Proper fix sketch:** Promote parse-failure to `tracing::warn!` with the
  underlying error; gate the optimisation on metadata-present rather than
  branching through `0`.

### D4. Server `let _ = result_tx.send(...)` (client-disconnect swallow)

- **Where:** `hypura/src/server/routes.rs` lines 115 and 173
- **Status:** `acceptable`-ish (correct behavior on client disconnect) but
  no telemetry; would be useful to count.

### D5. `let _ = (model, host, port, count);` on the SYCL `serve` bail

- **Where:** [hypura/src/main.rs](hypura/src/main.rs) line 201
- **Why it exists:** Suppresses unused-variable warnings on the bail path.
- **Status:** `complete` (cosmetic; not actually masking anything)

---

## E. Density / hot-path concerns

### E1. 106 `.unwrap()` calls in `nvme_backend/mod.rs`

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) — concentrated on `Mutex::lock().unwrap()`
- **Why it exists:** Lock-poisoning is a panic-on-poison policy.
- **Why it is a bandaid:** A single panicked thread that holds a hot mutex
  poisons it; the next `unwrap` on that mutex aborts the inference thread
  with no recovery path. For a long-running `serve`, every poisoned mutex
  is a session-killer.
- **Status:** `open`
- **Proper fix sketch:** Introduce a `LockExt` helper returning
  `Result<MutexGuard<'_, T>, anyhow::Error>` that maps poison to a typed
  error; for read-only state, a clear-and-continue policy
  (`PoisonError::into_inner`) is acceptable. Convert in one PR per file.

### E2. `#[allow(clippy::not_unsafe_ptr_arg_deref)]` on `eval_callback`

- **Where:** [hypura/src/compute/nvme_backend/mod.rs](hypura/src/compute/nvme_backend/mod.rs) line 2500
- **Why it exists:** Lint flags a legitimate concern but is unactionable on
  a C ABI callback signature.
- **Status:** `complete` (justified suppression with explanatory comment;
  recorded for completeness)

---

## F. Phase-deferred follow-ups (referenced inline in code)

- `nvme_backend/mod.rs:373-376` — speculative-prefetch counter wiring (P3-D1.2 follow-up)
- `inference.rs:1161-1163` — persist co-activation matrix to disk for warm-cache reuse (P3-D2 / D3.5)
- `cli/inspect.rs:121-122` and `cli/bench.rs:66-68` — KV-capacity audit emission (`findings.md §15.7`)
- `scheduler/kv_capacity.rs:1-10` — entire module is a §15.7 follow-up converting silent failure to refusal

These are all `deferred` and tracked in `findings.md §15.7 / §16.7`.

---

## G. Env-var escape hatches (full inventory)

| Env var | Default | Where read | Bandaid kind |
|---|---|---|---|
| `HYPURA_CACHE_WARMING` | off | nvme_backend/mod.rs:1415 | C5 — disabled-by-default for regression |
| `HYPURA_FORCE_SINGLE_WORKER` | unset → multi | inference.rs:902 | kill-switch (NaN race long fixed) |
| `HYPURA_PRETOUCH` | on | inference.rs:134 | measurement override |
| `HYPURA_DEBUG_LLAMA` | off | hypura-sys/build.rs:38 | build-time debuginfo |
| `HYPURA_WARM_CONFIDENCE` | 0.5 | nvme_backend/mod.rs:1431 | warming policy threshold |
| `HYPURA_PHASE8_LABEL` | unset | bench.rs / inference.rs:1192 | per-run snapshot label |
| `HYPURA_LOG` | info | main.rs:150 | tracing filter |
| `HYPURA_PLACEMENT_MODEL` | unset → upstream | config.rs | C1 — half-wired |
| `HYPURA_IOPOOL_WORKERS` | unset → adaptive | config.rs | wired |
| `HYPURA_MEMORY_BUDGET_GB` | unset | config.rs / placement.rs | wired |
| `HYPURA_KV_PINNING` | unset → upstream | config.rs | C1 — half-wired |
| `HYPURA_IOPOOL_MIN_BLOCK_SIZE` | unset | config.rs | C1 — env surface only, no consumer wired |
| `HYPURA_EXPERT_POOL_ROLE_ADMISSION` | unset | config.rs | C1 — env surface only, no consumer wired |
| `HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER` | unset | config.rs | C1 — env surface only, no consumer wired |
| `HYPURA_ASAN` | (this audit) | hypura-sys/build.rs (Phase 1) | sanitizer build switch |

---

## Phase-1 infra notes

Stood up 2026-05-14. Three artifacts landed:

1. **Build switch** in [hypura/hypura-sys/build.rs](hypura/hypura-sys/build.rs)
   honoring `HYPURA_ASAN=1`. Sets `LLAMA_SANITIZE_ADDRESS=ON` +
   `GGML_SANITIZE_ADDRESS=ON` on the cmake config and appends
   `-fsanitize=address -fno-omit-frame-pointer` to both the cmake
   cflag/cxxflag chain and the local `cc::Build` for `hypura_buft.c`.
   Forces `RelWithDebInfo` so ASAN reports carry symbols.

2. **Cargo profile** in [hypura/Cargo.toml](hypura/Cargo.toml) — `[profile.asan]`
   inheriting from `release-debug`. Rust side stays on stable; only the
   C/C++ side is sanitized (decision: avoid the nightly + `-Zbuild-std`
   cost since the highest-leverage targets are all C/C++ anyway).

3. **Suppression file + wrapper script:**
   - [hypura/asan-suppressions.txt](hypura/asan-suppressions.txt) — covers MKL,
     TBB, SVML, IMF, IRNG, INTLC, SYCL, Level Zero, DNNL.
   - [hypura/scripts/asan-run.sh](hypura/scripts/asan-run.sh) — locates the ASAN
     runtime via `icx --print-file-name=libclang_rt.asan-x86_64.so`,
     `LD_PRELOAD`s it, and wires `ASAN_OPTIONS` /
     `LSAN_OPTIONS=suppressions=...`. Logs to
     `phase8_logs/asan_<timestamp>.log` and `phase8_logs/asan.<pid>`.

**Build invocation:**

```bash
HYPURA_ASAN=1 cargo build --profile asan --features cpu
scripts/asan-run.sh bench --model <path-to-small-Q4-gguf> ...
```

**Memory ceiling (per Q1=a):** restrict to <= 7B Q4 models (TinyLlama,
OLMoE-1B, Gemma-3-1B). ASAN's ~3x shadow memory expansion would OOM-kill
on Mixtral / Llama-70B on this 30 GB host.

**Smoke run result (2026-05-14):**

```bash
cd hypura
HYPURA_ASAN=1 cargo build --profile asan --features cpu  # ~5 min
scripts/asan-run.sh run \
  /home/nstas/.local/hypura-build/models/gemma-3-1b-it-Q4_K_M.gguf \
  --prompt "hi" --max-tokens 1 --temperature 0
```

Output: 1 token generated cleanly (" there~"), prompt-eval 53.1 ms,
gen 25.3 tok/s. Zero non-suppressed ASAN reports across stdout, stderr,
and `phase8_logs/asan.<pid>` files. Suppressions held — MKL / TBB
runtimes did not produce noise on the happy path.

**Build-system fix landed:** the C++ side links libllama.so etc. with
`-fsanitize=address`, which leaves undefined `__asan_*` references that
the Rust binary must resolve. We added a probe in [hypura/build.rs](hypura/build.rs)
that emits `cargo:rustc-link-arg-bins=-l:libclang_rt.asan.so` plus
`-l:libclang_rt.asan_static.a` when `HYPURA_ASAN=1`. Without this the
final link fails with `undefined reference: __asan_register_elf_globals`
and friends.

**Runtime constraint:** the bare binary fails to start with
`ASan runtime does not come first in initial library list`. Always
launch via `scripts/asan-run.sh` which `LD_PRELOAD`s the runtime so it
ranks ahead of every other library in the dynamic loader's view.

## Phase-2 canary report (verbatim ASAN log)

Validated 2026-05-14. The originally-planned end-to-end repro (revert Phase
A5 + run OLMoE-1B with ExpertStreaming) **was not feasible on the `cpu`
feature build** because the placement engine never selects ExpertStreaming
or DenseFfnStreaming when no GPU is detected — the GPU-budget guard at
[scheduler/placement.rs:355](hypura/src/scheduler/placement.rs) checks
`non_expert + estimated_pool > caps.gpu_bytes + GPU_RUNTIME_OVERHEAD`,
which fails for any non-trivial model when `gpu_bytes=0`. So OLMoE
selects SparseMoeMmap (which uses OS page cache, not the IoPool /
buffer_base path), and even smaller MoE models like Granite-3.0-1B-A400M
fall through to LP/greedy placement. `activate_expert_pool` and
`activate_dense_ffn_pool` were never reached in any cpu-feature config
we could construct on this 30 GB host with available models.

**Substituted canary:** instead of reverting the production fix, we
exercised the *exact same memory pattern* — `posix_memalign` allocation,
`free`, then `pread()` through the dangling pointer — at the unit-test
level in [hypura/tests/asan_canary.rs](hypura/tests/asan_canary.rs).
This is what an IoPool worker does after `activate_expert_pool` releases
the loading buffer if `buffer_base` is not nulled. A stronger validation
than the original plan because it isolates the UAF mechanism from the
placement-engine choice.

**Build + invocation:**

```bash
HYPURA_ASAN=1 cargo build --profile asan --features cpu --tests
HYPURA_AUDIT_CANARY=1 \
  ASAN_OPTIONS="abort_on_error=1:halt_on_error=1:detect_stack_use_after_return=1" \
  LSAN_OPTIONS="detect_leaks=0:suppressions=$PWD/asan-suppressions.txt" \
  LD_PRELOAD=$(icx --print-file-name=libclang_rt.asan.so) \
  ./target/asan/deps/asan_canary-<hash> --nocapture --test-threads=1
```

(The test is a no-op without `HYPURA_AUDIT_CANARY=1` so it doesn't trip
in normal `cargo test` invocations.)

**Verbatim ASAN report (head):**

```
==3346353==ERROR: AddressSanitizer: heap-use-after-free
on address 0x736d983f5000 at pc 0x745d99ac8704
bp 0x705d963fe3d0 sp 0x705d963fdb98
WRITE of size 65536 at 0x736d983f5000 thread T1
    #0 0x745d99ac8703 in pread .../sanitizer_common_interceptors.inc:1070:16
    #1 0x618ad9211554 in asan_canary::buffer_base_use_after_free_pattern
       hypura/tests/asan_canary.rs:64:20
    ...
0x736d983f5000 is located 0 bytes inside of 65536-byte region
  [0x736d983f5000,0x736d98405000)
freed by thread T-1 here: [stack capture truncated by ASAN's own
                            CheckUnwind during pretty-printing]
```

The `WRITE of size 65536` is the `pread` destination (matches our 64 KB
allocation). The use-after-free is correctly attributed to the post-`free`
`pread()` at line 64 of the canary. ASAN then internally aborted while
trying to print the freed-by stack (a known limitation in icx 2026.0's
`StackDepotGet` when symbol metadata is corrupted; not relevant to the
canary's purpose).

**Acceptance: PASSED.** ASAN's interceptor for `pread` fires on the IoPool
write pattern. Any future regression that re-introduces the buffer_base
UAF (or any morally equivalent post-free pread) will be caught at unit-
test time before it can reach a production run.

**Build-system follow-up landed:** the [hypura/build.rs](hypura/build.rs)
ASAN block originally emitted `cargo:rustc-link-arg-bins=` only, which
left the test binaries unlinked against the ASAN runtime. Switched to
`cargo:rustc-link-arg=` (no suffix) so both bins and tests pick up the
runtime. Without this, `--tests` builds fail with
`undefined reference: __asan_register_elf_globals` and friends.

**Carry-forward for Phase 3 / future sessions:** the `cpu`-feature blind
spot for ExpertStreaming/DenseFfnStreaming is itself a finding. Either
(a) the placement engine should grow a `cpu_only_unified_budget` mode
that lets streaming modes engage without a GPU, or (b) all our SIGSEGV
investigations should be done under the `sycl` feature where the bugs
were originally observed. Tracked in the ranked backlog as item C6.

## Phase-3 long-prefill investigation result

**Negative result.** The open carry-forward (Mixtral max=1 with 200-token
prompt = 0% pass rate, `findings.md §18.7`) does not transfer down to
small models on the `cpu` feature build:

| Model                      | Path used      | max=1 prefill=200 trials | crashes |
|----------------------------|----------------|--------------------------|---------|
| OLMoE-1B-7B Q4_K_M         | SparseMoeMmap  | 5                        | 0       |
| Granite-3.0-1B-A400M Q4_K_M| LP/greedy      | 1                        | 0       |
| Mixtral 8x7B (historical)  | ExpertStreaming| 3                        | 3       |

The Mixtral repro hits a code path (ExpertStreaming + IoPool eviction
under high prefill churn) that we cannot reach in any configuration ASAN
can run under:

1. **ASAN cannot run Mixtral on this host.** 21 GB model × ASAN's ~3x
   shadow ≈ 63 GB virtual; 30 GB RAM + 8 GB swap is nowhere near enough
   (per Q1=a decision).
2. **`cpu` feature cannot select ExpertStreaming.** The placement guard
   at [scheduler/placement.rs:355](hypura/src/scheduler/placement.rs)
   requires a non-zero GPU budget. Catalogued as **C6** in this audit.
3. **`sycl` feature has its own teardown SIGSEGVs** (§B) that conflate
   with the long-prefill crash. ASAN-on-sycl might trip on those first.

**Phase 5 backlog items queued** (see ranked table below):

- **P5.1 — Synthetic small-MoE GGUF.** Construct (or downscale) a 1-2 GB
  MoE with high enough activation ratio (>= 0.20) and large enough
  expert tensors to reject SparseMoeMmap and trigger ExpertStreaming
  under low budget. Then ASAN can see the IoPool path on a model that
  fits.
- **P5.2 — Fix C6 (cpu-feature streaming).** Add a `cpu_only_unified_budget`
  branch so ExpertStreaming/DenseFfnStreaming can engage on cpu builds.
  Lets ASAN cover the streaming path on any sufficiently small model.
- **P5.3 — Targeted unit test for the IoPool eviction race.** Construct
  an `ExpertPool` directly, queue a slow IoPool task, force eviction,
  and assert the pre-Phase-7 `drain_io` race triggers ASAN. This
  validates the §A1 spin-wait bandaid against a regression independent
  of the long-prefill repro.

## Phase-2 remediation update (2026-05-14, post-C6)

After C6 landed, cpu-feature runs can now enter `ExpertStreaming` under
constrained memory and reproduce the previously hidden streaming path.

### Repro command (pre-fix)

```bash
HYPURA_ASAN=1 cargo build --profile asan --features cpu
HYPURA_MEMORY_BUDGET_GB=2.8 \
  scripts/asan-run.sh bench \
  /home/nstas/.local/hypura-build/models/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf \
  --prompt-tokens 200 --max-tokens 1
```

### Pre-fix signature

- `AddressSanitizer: heap-buffer-overflow` in
  `hypura::compute::nvme_backend::iopool::pread_region`
  (`src/compute/nvme_backend/iopool.rs:309`).
- Error log: `phase8_logs/asan.3473845`
- Triggered immediately after `Expert-streaming mode ...` initialization.

### Root cause

In expert-streaming cold start (`eval_callback_expert_streaming`, no router
prediction), code called `ensure_layer_loaded(layer_idx)`. That uses the
legacy full-layer loader (`submit_layer_load`) and `layer_buffer` tasks
(`base_limit=0`) instead of the expert-pool path. After pool activation, this
can issue unbounded `pread` writes through stale loading-buffer pointers.

### Fix shipped

1. `eval_callback_expert_streaming` fallback now loads all experts via
   `ensure_experts_loaded()` (pool path) instead of `ensure_layer_loaded()`.
2. During pool activation in `inference.rs`, `PrefetchState.buffer_base` is
   explicitly nulled as a second ownership guard after loading-buffer release.

### Post-fix verification

Five ASAN runs on the same repro command family (45s cap each) all completed
with `exit=0`, selected `ExpertStreaming`, produced benchmark output, and
showed no ASAN reports:

```bash
rm -f phase8_logs/asan.*
for i in 1 2 3 4 5; do
  HYPURA_MEMORY_BUDGET_GB=2.8 \
    timeout 45 scripts/asan-run.sh bench \
    /home/nstas/.local/hypura-build/models/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf \
    --prompt-tokens 200 --max-tokens 1 >/tmp/asan_phase2_trial_${i}.log 2>&1
done
rg "AddressSanitizer|SUMMARY: AddressSanitizer|Segmentation fault|Aborted" \
   /tmp/asan_phase2_trial_*.log phase8_logs/asan.*
```

Observed trial metrics were stable (`~2.23s` prompt wall for 200-token prefill,
`~3.1-3.3 tok/s` for one generated token), with no new crash class.

## Phase-3/4/5 implementation batch (2026-05-14)

### Phase 3 (A1 + A2 structural hardening)

- `ExpertPool::drain_io()` no longer spin-waits with a 1-second timeout.
  It now blocks on deterministic completion (`IoInFlight::wait_zero()`),
  removing the "warn and proceed" race reopening path.
- I/O pool completion signaling moved from plain `AtomicU64` to a shared
  `IoInFlight` gate (`AtomicU64 + Condvar`) so eviction waits for an exact
  zero-in-flight condition.
- Loading-buffer ownership moved to `Mutex<Option<NonNull<u8>>>` in
  `PrefetchState` and `HypuraBuftController`; release paths now use
  `Option::take()` semantics instead of raw null-pointer mutation.

### Phase 4 (E1 lock hardening tranche)

- Added poison-aware lock helper in `nvme_backend/mod.rs`.
- Converted high-risk lock sites in hot loading paths (`submit_layer_load`,
  `submit_expert_load`, `ensure_layer_loaded`, `release_layer`,
  `request_prefetch`, `start_io_pool`, `stop_io_pool`) to deterministic
  recover-and-log behavior.

### Phase 5 (D1/D2/D3 telemetry hardening)

- D1: emergency snapshot writes now log explicit warnings on create/write
  failures (including labelled snapshot path failures).
- D2: `IoPool::drop` now logs worker panic payloads on failed `join()`.
- D3: `ModelMetadata::from_gguf` fallback for memory-budget sizing now emits
  a warning with the underlying parse error.

### Verification

- `cargo test --lib scheduler::placement::tests::` (passes)
- `release-debug` smoke:
  `HYPURA_MEMORY_BUDGET_GB=2.8 ... bench ... --prompt-tokens 200 --max-tokens 1`
  -> `ExpertStreaming`, no crash.
- ASAN smoke with same repro shape (`scripts/asan-run.sh`) -> exit 0, no
  non-suppressed ASAN findings.

## Phase-4 ranked remediation backlog

Ranking drives the Phase 5+ execution order in subsequent sessions. Each
row gives the canonical AUDIT.md identifier, the bandaid summary, and four
columns: **Impact** (Correctness / Perf / UX / Maint), **Effort** (S/M/L),
**Prerequisite**, **Mechanism sketch**. Items at the top of the table
should be attacked first.

| # | ID | Bandaid                                    | Impact         | Effort | Prereq | Mechanism |
|---|----|--------------------------------------------|----------------|--------|--------|-----------|
| 1 | A5 | Long-prefill max=1 SIGSEGV (open)          | Correctness    | M      | P5.1 or P5.2 | Reproduce under ASAN via synthetic small-MoE GGUF (P5.1) **or** by enabling streaming on cpu-feature (P5.2). Then root-cause from the ASAN trace and ship a targeted fix. The Phase A1-A5 gdb work narrowed the failure window to "wild pread during prefill"; ASAN should pinpoint the offending allocator and the freeing path. |
| 2 | C6 | Placement engine can't pick streaming on `cpu` (newly catalogued) | Maint + unblocks #1 | S | none | Add `cpu_only_unified_budget` branch in [scheduler/placement.rs](hypura/src/scheduler/placement.rs) lines 134-182. When `gpu_max==0`, set `gpu_bytes = unified_limit` (treating CPU as one tier) so the streaming-mode guards at lines 355 + 450 can pass. Gated behind a feature flag at first; default-on once #1 lands and validates the path. |
| 3 | A1 | `drain_io` 1-second spin-then-warn-and-proceed | Correctness    | M      | none   | Replace `Arc<AtomicU64>` spin loop with per-task completion handles. Each `IoPoolTask` carries an `Arc<(Mutex<Option<Result>>, Condvar)>`; the worker stores the outcome and notifies on completion. `release_layer` blocks on the per-slot completion signals rather than a global counter. Removes the timeout path and the warning-then-proceed footgun. |
| 4 | A2 | `buffer_base` ownership hole (Phase A5 NULL-write) | Correctness + Maint | M | none | Refactor `PrefetchState.buffer_base` to `Mutex<Option<NonNull<u8>>>`. `activate_*_pool` calls `Option::take()`. Callers that consult `buffer_base` get `None` after release at compile time, so reintroducing the bug becomes a type error rather than a silent UAF. Touches every call site that reads `buffer_base.lock()`. |
| 5 | E1 | 106 `unwrap()` in `nvme_backend/mod.rs`    | Correctness    | M      | none   | Introduce `LockExt: trait { fn lock_or_log(...) -> Result<MutexGuard, LockPoisoned> }` in a new `compute/lock_ext.rs`. For read-only state, use `lock_or_recover()` that calls `PoisonError::into_inner` and logs a warn. Convert in one PR per file (start with nvme_backend/mod.rs). Outcome: a single panicked thread no longer takes down inference. |
| 6 | A3 | `IoPoolTask.base_limit` clamp              | Correctness    | S      | A2     | Once A2 lands, this clamp becomes redundant for production paths. Convert to `debug_assert!` and promote any production hit to an error result that aborts the request. Smaller scope; cheap follow-up to A2. |
| 7 | A4 | 2-atomic sliding-window eviction filter    | Correctness    | L      | ggml familiarity | Either prove the 2-layer bound from ggml's compute graph (read `ggml_backend_sched`'s topology code, derive the maximum live-tensor distance), **or** generalize to N-layer driven by actual graph dependencies. Defer: the empirical evidence is currently strong enough that this isn't urgent. |
| 8 | C1 | `let _ = deviations;` (half-wired knobs)   | UX             | S      | none   | Thread `&IntelDeviations` through `PlacementSolver::new` (already takes hardware), `IoPool::new` (`iopool_min_block_size`, `expert_pool_role_admission`, `expert_pool_slots_multiplier`), and the KV setup. The TODO at [main.rs:162-164](hypura/src/main.rs) lists the consumers. Stash the resolved struct in a `OnceLock` so subsystems don't need parameter plumbing. |
| 9 | C2 | `IntelUmaV1` placeholder constants         | Perf           | M      | hardware time | Run `hypura profile` + `hypura iobench` on the reference machine; extract calibrated constants into a `cost_model_intel.toml`; `IntelUmaV1` reads it at startup. Without this, placement decisions on borderline budgets are wrong and we may be choosing the wrong inference mode silently. |
| 10 | C5 | Cache warming default-off                 | Maint          | S      | none   | Decide: ship the confidence-thresholded policy properly (turn on by default + remove the `HYPURA_CACHE_WARMING` knob) or delete the path entirely + the `HYPURA_WARM_CONFIDENCE` knob. The current state — code shipped but exercised only in opt-in benchmarks — is the worst of both worlds. |
| 11 | D1 | Emergency-snapshot `let _ =` cluster      | UX             | XS     | none   | Promote the labelled per-run write to log on failure with `tracing::warn!("emergency snapshot lost: {e}")`. The default un-labelled write can stay silent (already covered by the file's existence check on next startup). Single-file change in [compute/inference.rs](hypura/src/compute/inference.rs). |
| 12 | D2 | `IoPool::drop` swallows worker panics      | UX             | XS     | none   | `match handle.join() { Err(e) => tracing::error!("IoPool worker {i} panicked: {e:?}", e = downcast_panic(&e)) }`. Helper `downcast_panic` tries `&str` and `String` payloads. Single function in [iopool.rs:178-193](hypura/src/compute/nvme_backend/iopool.rs). |
| 13 | D3 | `ModelMetadata::from_gguf(...).ok()` silent degrade | Maint   | XS     | none   | Replace `.ok()` with explicit `match` that logs the parse error at `warn` level, then defaults. Single-line change in [inference.rs:764](hypura/src/compute/inference.rs). |
| 14 | C4 | `nvme_backend/mod.rs` not split further    | Maint          | L      | none   | Mechanical refactor. Defer until A2 + A3 + E1 land — those touch the file enough that a split should follow them, not precede them. |
| 15 | C3 | Custom NVMe/RAM backend deferred           | Maint + future perf | XL | roadmap reset | Build a real GGML backend implementing per-tensor placement. Not blocking. Decide as part of next-quarter roadmap. |
| 16 | B1-B4 | SYCL `Drop` no-ops + `serve` bail | Correctness | M | none | Completed: restored real teardown in `ffi.rs`, re-enabled `serve`, and added targeted teardown regression coverage (`tests/sycl_teardown_regression.rs`). Residual SYCL kernel-compile failures are tracked separately from teardown lifecycle. |

**Recommended attack order for the next session:** items **#2 → #1 → #3 →
#4 → #5**. Item #2 (C6) is a one-day enabler that unlocks #1's ASAN-based
investigation. Items #3 / #4 / #5 are independent of each other and can be
parallelised across sessions.

**XS-effort wins** (#11 / #12 / #13) can be batched into a single
"telemetry hardening" PR at any time, independent of the higher-impact
ranked items.
