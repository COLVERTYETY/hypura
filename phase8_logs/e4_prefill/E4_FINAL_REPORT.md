# E4 prefill optimisation frontier — final report

## TL;DR

The plan's central hypothesis ("prefill is dominated by Hypura overhead;
removing it gets us to 50-100 tok/s prefill") was **falsified by the
stock-baseline measurement**. Hypura's prefill on Mixtral 8x7B Q3_K_M
at Arrow Lake-U is already at the hardware ceiling (6.5 vs stock's
6.14 tok/s). The real frontier is **decode**, where stock runs 5.07
tok/s and we were leaving 5x on the table.

E4 delivered a **+87% decode improvement** (0.8 -> 1.5 tok/s at 16 GB
budget on 2K+128 prompt) via **partial MoE residency**, plus a
correctness fix for batched prefill that closes a silent multi-batch
expert-load bug.

## Results summary (Mixtral 8x7B Q3_K_M, 2K prefill + 128 decode)

| Configuration                                       | Prefill steady | Decode steady | Decode p50 | Pool admissions | Wall   |
|-----------------------------------------------------|---------------:|--------------:|-----------:|----------------:|-------:|
| **Stock llama.cpp**                                 |    6.14 tok/s  |   **5.07** tok/s | n/a       |               0 | (oracle) |
| Hypura baseline (post-substrate-sprint)             |    6.1 tok/s   |    0.8 tok/s  | 1177 ms    |          11,184 | 8:20   |
| + E4.4 (HYPURA_PREFILL_SKIP_PREDICT)                |    6.7 tok/s   |    0.8 tok/s  | 1149 ms    |          10,764 | 7:46   |
| **+ E4.2 Mode 2 (HYPURA_MOE_RESIDENT, 17/32 resident)** | **6.4 tok/s** | **1.5 tok/s** | **650 ms** |   **4,236** | **6:54** |
| + E4.3 (n_batch=2048 on top of Mode 2)              |    4.3 tok/s*  |    1.6 tok/s  | 649 ms     |           4,236 | 6:41   |

*Prefill steady drops at n_batch=2048 because there are only 2 batches
total and the steady metric drops the first (huge) batch, leaving only
one tiny tail batch. The aggregate (`prompt_eval` 298.8 s = 6.9 tok/s)
matches the n_batch=512 case.

vs stock decode (5.07): gap closed from 6.3x (baseline) -> 3.4x (E4.4)
-> 3.2x (Mode 2). The residual 3.2x gap is dominated by the 15 of
32 layers that still pay the streaming-pool cost at the 16 GB budget.

## What worked, what didn't

### Worked

- **Correctness fix in `intercept_router_output`** (audit P0). Captured
  the UNION of routed expert IDs across all batch tokens instead of
  the last-token-only behaviour. Closes silent-corruption hazard during
  multi-batch prefill that was previously masked by Mixtral's residual
  paths producing model-like-but-degraded output.
- **E4.0 instrumentation** (`prefill_batch_ms`, `tok_per_sec_prefill_steady`,
  `time_to_first_token_ms`, `decode_token_ms`). Revealed first-batch
  cold-load takes 17 s of NVMe I/O on top of compute; subsequent
  batches match stock.
- **E4.1 stock baseline** as the ceiling reference. Without this we
  would have spent days chasing a phantom 10x prefill win.
- **E4.4 `HYPURA_PREFILL_SKIP_PREDICT`**. +10% prefill steady, no
  regressions. Default-on after the union-fix made the post-router
  load semantically correct.
- **E4.2 Mode 2 `HYPURA_MOE_RESIDENT=on` (partial residency)**.
  Headline win. At 16 GB budget, holds 17 of 32 MoE layers in a
  non-evicting buffer; the eval_callback short-circuits expert
  loading for those layers entirely. Decode p50 halves, admissions
  drop 62%, decode tok/s nearly doubles.

### Didn't work / dropped

- **E4.2 Mode 1 (full residency for ALL streamed layers)**. Operating
  window is empty on Mixtral 8x7B on this 30 GB host: at budgets large
  enough to fit ~21 GB of resident MoE, the placement solver picks
  FullResident and bypasses streaming entirely. Mode 1 code is shipped
  (`activate_resident_moe` with `max_bytes=0` semantics) but is dead
  code in the current model/hardware combination. May be useful on
  64 GB+ hosts running smaller MoEs that still trigger streaming.
- **E4.3 n_batch=2048**. Marginal (+3%) — both the n_batch=512 and
  n_batch=2048 prefill aggregate to ~6.5 tok/s because we are at the
  compute ceiling. Larger batch reduces per-batch overhead, but
  per-batch overhead is a small fraction of compute at this batch size.
  Default `n_batch=512` stays.

## Files changed

- [src/cache/neuron_cache.rs](../../src/cache/neuron_cache.rs) — no
  changes this sprint; substrate-wiring already added per-layer
  counters used here.
- [src/cli/bench.rs](../../src/cli/bench.rs) — `--n-batch` CLI arg,
  prefill_batch_ms / prefill_steady display, new JSON fields.
- [src/cli/...](../../src/cli) — wiring through main.rs.
- [src/compute/inference.rs](../../src/compute/inference.rs):
  - `GenerationResult` gains `prefill_batch_ms` and
    `tok_per_sec_prefill_steady`.
  - Prefill loop captures per-batch wall times.
  - `HYPURA_MOE_RESIDENT` activation block (Mode 2 wiring).
- [src/compute/nvme_backend/mod.rs](../../src/compute/nvme_backend/mod.rs):
  - `intercept_router_output` correctness fix (union across batch).
  - `last_router_n_tokens: AtomicU32` for prefill detection.
  - `HYPURA_PREFILL_SKIP_PREDICT` gate in `eval_callback_expert_streaming`.
  - `PrefetchState.resident_moe_*` fields + Drop.
  - `activate_resident_moe` / `activate_resident_moe_capped` methods.
  - `rewrite_resident_moe_ptrs` and short-circuit in eval_callback.
  - Skip speculative prefetch lookahead for resident layers.

## Env knob surface (this sprint)

| Env var                              | Default | What it does                                                                        |
|--------------------------------------|---------|-------------------------------------------------------------------------------------|
| `HYPURA_PREFILL_SKIP_PREDICT`        | `on`    | Skip pre-router predict-load during multi-token batches. (Correctness depends on this + the intercept_router_output union fix.) |
| `HYPURA_PREFILL_SKIP_THRESHOLD`      | `1`     | n_tokens above which to consider "prefill batch."                                   |
| `HYPURA_MOE_RESIDENT`                | `off`   | Enable partial MoE residency (Mode 2).                                              |
| `HYPURA_MOE_RESIDENT_BUDGET_GB`      | auto    | Cap on resident MoE allocation. `auto` = available - 1 GiB safety.                  |

## Recommendations for opencode UX

Mixtral 8x7B at 16 GB budget with the E4 stack (Mode 2 + skip-predict)
delivers ~6.4 tok/s prefill + 1.5 tok/s decode. For a 2K + 1K opencode
interaction: 5.2 min prefill + 11.4 min decode = **~16.6 min**. Stock
unconstrained would be ~9 min. Hypura at 16 GB is now 1.85x slower
than unconstrained stock — was 2.45x before E4 and 4x before the
substrate-wiring sprint.

Open paths to close the remaining gap:

1. **KV-cache reuse across requests**: opencode shares prefix (system
   prompt, project context). A persistent KV cache amortises the 5 min
   prefill over multiple turns. Out of scope for E4; flagged for the
   next sprint.
2. **Larger pool slots on the streaming layers**: the 15 non-resident
   layers churn 4,236 admissions per 128 decode tokens (33/token,
   over-fetching 15 streamed layers each token). LFRU eviction
   (roadmap3 §5) plus `HYPURA_EXPERT_POOL_BUDGET_GB` tuning could
   tighten this.
3. **Smaller resident model**: Gemma-4 26B-A4B at 16 GB budget will
   likely fit fully resident, eliminating streaming entirely.

## Raw artefacts

- `CORRECTNESS_AUDIT.md` — the multi-batch prefill expert-load audit.
- `STOCK_BASELINE.md` — stock llama.cpp pp2048 + tg128 measurements.
- `baseline_post_audit_16gb_p2k_d128.log` — pre-E4-knob baseline with
  new instrumentation (corrects "0.95 hit rate" → 0.124 measured).
- `e4_4_skip_predict_16gb_p2k_d128.log` — E4.4 alone.
- `e4_2_mode1_resident_28gb_p2k_d128.log` — Mode 1 attempt (placement
  picked FullResident; Mode 1 code did not activate).
- `e4_2_mode2_16gb_p2k_d128.log` — Mode 2 headline (17/32 resident).
- `e4_3_nbatch2048_16gb.log` — n_batch=2048 stacked on Mode 2.
- `stock_llama_bench_mixtral.log` — pp2048 ceiling.
- `stock_llama_bench_mixtral_decode.log` — tg128 ceiling.
