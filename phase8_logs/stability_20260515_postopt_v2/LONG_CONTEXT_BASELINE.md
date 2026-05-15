# Long-context Mixtral baseline + roadmap3 decision gate

Measurements with the substrate-wiring sprint v2 (cache/pool desync fixed,
honest per-layer instrumentation, explicit pool budget knob,
warmup-discarded steady-state tok/s).

## Headline matrix

Mixtral-8x7B Q4_K_M, Arrow Lake-U, `prompt-tokens 2048 --max-tokens N`,
`HYPURA_IGNORE_EOG=1` to force the configured generation length past
natural EOS. Bench harness: `hypura bench --force`.

| Cell                                    | Total | Pool  | Prefill tok/s | Decode (avg / steady) tok/s | Hit rate | p50 / p95 ms | Wall   |
|-----------------------------------------|------:|------:|--------------:|----------------------------:|---------:|-------------:|-------:|
| 16 GB, default pool, 2K+512 (reference) | 16 GB | 5.8 GB | 6.5          | 0.9 / 0.9                    | 0.137    | 1164 / 1232  | 15.4 m |
| 12 GB, default pool, 2K+256             | 12 GB | 5.8 GB | 6.4          | 0.9 / 0.9                    | 0.135    | 1153 / 1228  | 10.4 m |
| 20 GB total + explicit 10 GB pool, 2K+256 | 20 GB | 10.6 GB | 6.3        | 1.0 / 1.0                    | 0.140    | 982 / 1042   |  9.8 m |

Per-layer hit-rate distribution at the 20 GB / 10 GB pool cell
(`~/.hypura/runtime_stats/mixtral.json`):

```
L 0..L22: 0.10-0.20, mean 0.14, uniform
L23..L31: 0 (GPU/RAM-resident, not in streaming path)
```

## What this overturns

### The morning baseline RECAP claimed `pool_hit_rate=0.95`. The real number is 0.14.

The `0.95` was an artifact of the cache/pool state desync bug
(speculative pre-eviction in `load_experts_pooled` that pre-evicted
NeuronCache entries for layers the allocator did not actually evict).
After the fix (`allocate_layer_with_hint` returns the layers actually
evicted; cache invalidation runs only on those), the hit-rate metric
honestly reports the avoidance behaviour at expert/(layer,expert,type)
grain. Token throughput is unchanged (1.06 → 1.03 vs 1.06 post-fix)
because the underlying I/O behaviour was always correct — only the
counter was wrong.

### roadmap3's decision-tree branch flips

`mean_hit_rate at 16 GB` is **0.14**, not 0.95. By roadmap3 §10's own
gating, we are firmly in the **Pessimistic** regime (`< 0.50`), not
the Optimistic one (`> 0.85`). The "this plan terminates after Day 1"
recommendation is OFF the table; the algorithmic-cache-policy work in
roadmap3 §4-§6 is now properly motivated.

### Per-layer shape is uniform — Experiment 3 is OUT

roadmap3 §6 (entropy-proportional cap allocation) is gated on
per-layer hit-rate variance > ~0.15 between best and worst layers.
Our streaming layers (L0-L22) span 0.10-0.20 — a 0.10 spread,
**below the gate**. No layer is the bad outlier the Granite-9
pattern would require. Per roadmap3's own gating logic, entropy-prop
allocation would be a wash on Mixtral. Dropped from the experiment
list.

### Layers 23-31 are not in the streaming path

Hypura's placement solver puts Mixtral's last 9 layers on the
GPU/RAM-resident tier under the 20 GB budget cell (probably similar
on the 16 GB and 12 GB cells given identical hit-rate aggregates).
This means the per-token I/O on Mixtral expert-streaming is touching
only 23/32 = 72% of the architecture. Our pool of 11 layers
(at the 10 GB explicit-budget cell) covers ~48% of the streaming
layers — explaining why the hit rate is stuck near the geometric
"layers retained / layers in streaming-set" ratio.

### Prefill dominates wall time, not decode

A 2K-token prompt takes **5.2 minutes of prefill** before any token
streams out. Decode at ~1 tok/s adds another ~10 minutes for 512
generated tokens. The user-visible "time to anything useful" on a
realistic opencode interaction (2K context + code generation) is
gated by prefill, not by the cache-policy work roadmap3 prescribes.
This was completely invisible in the morning's `--prompt "hello"
--max-tokens 8` measurement.

The decode-policy work still matters once prefill is mitigated; but
funding it before prefill optimisation would chase a 1-1.5x improvement
in the smaller cost while the dominant cost is untouched.

## What this confirms

- The decode steady-state rate is stable around 0.9-1.0 tok/s across
  budgets, with sub-linear improvement from larger pools (5.8 GB →
  10.6 GB pool: +11% decode tok/s, +18% fewer admissions).
- The hit-rate metric is now honest and per-layer-broken-down. We can
  diagnose policy / sizing decisions against real data instead of
  the 0.95 illusion.
- The explicit `HYPURA_EXPERT_POOL_BUDGET_GB` knob works as intended:
  pool sizing is now decoupled from context-length-driven KV pressure,
  letting future bench cells compare cache policies at fixed pool
  size across different context budgets.
- `tok_per_sec_steady` (post-warmup) is preserved across short-prompt
  (1.06 tok/s at 32 tokens) and long-prompt (0.9-1.0 tok/s at 512+
  tokens), validating the warmup-discard methodology.

## Decision (gate from the plan: which experiment next?)

```mermaid
flowchart TD
    G{"mean_hit_rate at 16 GB ?"}
    G -->|"0.14 measured"| P["Pessimistic regime"]
    P --> Heap1{"Per-layer shape?"}
    Heap1 -->|"uniform (var 0.10)"| Drop3["DROP roadmap3 §6 (entropy-prop)"]
    Heap1 -->|"uniform"| Eviction["roadmap3 §5 LFRU eviction CANDIDATE"]
    P --> Prefill["NEW: prefill is the dominant wall cost"]
    Prefill --> PrefillExp["E4 prefill optimisation experiments"]
```

**Selected next experiment: E4 (new — prefill optimisation), not E2
(LFRU eviction).**

Rationale: decode policy work has a measured ceiling of ~1.5x (the
gap between current 1.0 tok/s and a theoretical 100%-hit, no-evict
rate of ~1.5 tok/s bounded by attention compute on a 4P-core box).
Prefill at 6.5 tok/s on 2K is the user-visible cost dominator at any
opencode interaction with non-trivial context. Even modest prefill
gains (2x → 13 tok/s prefill = 2.5 min instead of 5 min) move the
needle on UX far more than a perfect decode cache.

LFRU stays on the backlog as the next-after-prefill item once prefill
is in a better place.

## Concrete next-up E4 — prefill optimisation experiments

Three candidate axes, listed in expected-leverage order. None of these
require the cache-policy work; all are independent.

1. **Eager expert preload during prompt tokenisation.**
   Mixtral routes top-2-of-8 per token; with 2048 prompt tokens, the
   law of large numbers virtually guarantees that ALL 8 experts of
   every streamed layer will fire across the prompt. Pre-loading all
   8 experts of every streamed layer once (instead of letting the
   per-batch eval_callback pull each one as it is touched) trades
   ~21 GB of one-time I/O against not-doing-the-same-I/O-batch-after-
   batch. Estimated effect: prefill 6.5 → 15-25 tok/s on 2K prompts.

2. **Prefill batch sizing.**
   Current `n_batch=512` produces 4 forward passes for a 2048 prompt.
   Each forward pass currently re-loads expert weights that the
   previous forward pass already loaded (pool churns under the
   batched access pattern). Larger batches (1024 or 2048) would
   reduce the per-batch-overhead. Caveats: compute buffer scales
   with `n_batch²` (KV memory grows linearly); have to verify at
   16 GB. Estimated effect: -50% prefill time if compute buffer fits.

3. **Skip mid-prefill router interception.**
   `intercept_router_output` runs on every layer per forward pass.
   During prefill its output is not used for prefetch decisions
   (next-token prefetch only). Bypassing it during prefill saves a
   ggml_backend_tensor_get + parse per layer per batch. Estimated
   effect: small (~2-5% prefill), but cheap.

## Backlog still alive

- LFRU eviction (roadmap3 §5). Run AFTER E4 lands.
- Per-slot generation counters (audit R2). The "drain_io serialises
  speculative against synchronous" problem is no closer to resolved;
  pool-mode speculative prefetch is still off by default behind
  `HYPURA_POOL_SPECULATIVE_PREFETCH`. If E4 makes prefill fast, decode
  becomes the bottleneck again and unlocking speculative-prefetch
  becomes valuable.

## Backlog newly closed (not pursuing)

- roadmap3 §6 entropy-prop cap allocation: gated out by uniform
  per-layer distribution.
- roadmap3 §8 calibrated predictor: gated out because Hypura has
  ground-truth router introspection.
- ESS substitution: gated out by roadmap3's own decode-time
  measurement on a sibling system.
- Cross-layer lookahead prefetch heads: gated out by both
  roadmap3 measurements and our own (`HYPURA_EXPERT_LOOKAHEAD=3`
  regressed wall time in the sprint).

## Raw artefacts

- `mixtral_16gb_p2k_d512.log` — production reference (2048 prefill +
  512 decode at 16 GB).
- `mixtral_12gb_p2k_d256.log` — high-pressure cell.
- `mixtral_20gb_pool10_p2k_d256.log` — explicit-pool-budget validation.
- `mixtral_16gb_32t_postdesync.log` — short-prompt regression check
  confirming desync fix did not regress wall time.
- `~/.hypura/runtime_stats/mixtral.json` — per-layer hit/miss
  breakdown (latest run overwrites; copy off before each cell when
  preserving snapshots matters).
