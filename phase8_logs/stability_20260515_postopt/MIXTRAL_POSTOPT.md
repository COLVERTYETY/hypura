# Mixtral expert-streaming perf check — substrate-wiring sprint (2026-05-15 PM)

## Reference config

- Host: `21R2S3K400`, Intel Core Ultra 7 265U, 30.8 GB LPDDR5X UMA
- Build: `target/release/hypura` (cpu feature, no SYCL)
- Model: Mixtral-8x7B Q4_K_M (~21 GB on disk)
- Env: `HYPURA_MEMORY_BUDGET_GB=16` (everything else unset)
- Cmd: `hypura run …mixtral.gguf --prompt "hello" --max-tokens N --temperature 0`

## Headline numbers

| Config                                | Tokens | Wall   | Gen tok/s | hit_rate | Major page faults |
| ------------------------------------- | -----: | -----: | --------: | -------: | ----------------: |
| RECAP baseline (this morning)         |      8 | 26.4 s |      0.50 |      n/a |               n/a |
| Sprint v1 (lookahead=3, cap=36)       |      8 |  149 s |      0.07 |    0.752 |            39,298 |
| Sprint v2 (lookahead=1, cap=36)       |      8 |  144 s |      0.08 |    0.752 |            62,536 |
| Sprint v3 (lookahead=1, cap=18)       |      8 |  136 s |      0.08 |    0.450 |            15,092 |
| Sprint v4 (v3 + revert task-coalesce) |      8 |  124 s |      0.09 |    0.447 |            11,966 |
| **Sprint v5 (v4 + speculative pool prefetch opt-in)** |      8 | **29.7 s** | **0.77** | **0.950** |          **170** |
| **Sprint v5, longer run**             |     32 | **52.6 s** | **1.03** | **0.956** |          **106** |

## Read

The headline win is **+54% tok/s** on the 8-token check and **+106%** on the
32-token check vs the morning RECAP baseline of 0.50 tok/s. The 32-token
number is materially closer to interactive (≈1 tok/s sustained) than any
previous Mixtral 16 GB datapoint on this hardware.

## What helped vs what hurt

### Net wins kept in the default config

- **Step 1 fix (deferred `cache.mark_loaded`)**: the worker now marks the
  neuron cache only after the pread succeeds. Removes a silent
  compute-on-stale-data landmine and makes the `pool_hit_rate` telemetry
  a real measurement instead of an "ack ack received" counter. Probably
  the largest single contributor to the hit-rate jump from 0.45 → 0.95
  once we stopped polluting LRU with speculative-but-not-yet-loaded
  entries.
- **`HYPURA_PRETOUCH` default-off for streaming modes**: previously the
  kernel issued WILLNEED across the full 21 GB model file and contended
  with IoPool pread on the same NVMe queue. Page-fault counts confirm
  the win (was running 1k+ major faults per token; now sub-100 across
  the whole run).
- **Telemetry feedback loop** (`~/.hypura/runtime_stats/`): the next
  session's placement solver will see the measured 0.95 hit rate instead
  of the 0.965 PowerInfer-2 constant. Not yet visible in throughput;
  closes the open-loop bug the audit identified.
- **Drop order, OS-overhead consolidation, IntelUmaV1 wiring**: no
  measurable throughput impact, but resolves the audit C2 / C1
  "scaffolded but disconnected" cluster.

### Reverted / gated to opt-in after measurement

- **Pool-mode speculative prefetch** (`submit_expert_load_pool`):
  re-enabling the previously-no-op speculative path looked like the
  highest-leverage perf fix on paper, but the
  `drain_io()` synchronization point inside `ExpertPool::allocate_layer`
  serializes the synchronous load against all in-flight speculative
  loads. Net effect on Mixtral 16 GB was a 5-6× wall-time regression
  (decode per token climbed from ~1.5 s to ~12 s). Until per-slot
  generation counters land (audit R2), pool-mode speculative prefetch
  is now opt-in via `HYPURA_POOL_SPECULATIVE_PREFETCH=on`.
- **Deeper expert-prefetch lookahead** (default `HYPURA_EXPERT_LOOKAHEAD`
  back to 1): for the same reason — 3× admissions per layer triggered
  3× more `drain_io` waits on a pool that holds only ~6 layers at this
  budget. Opt-in via `HYPURA_EXPERT_LOOKAHEAD=N`.
- **Pool slot cap** kept at 18 (was tentatively raised to 36): with
  Mixtral's 323 MB slot size, cap=36 ate 11.6 GB of a 12.9 GB budget
  and forced kernel paging. `HYPURA_EXPERT_POOL_SLOTS_MULTIPLIER` still
  widens it for users on roomier hosts; `pool_slots` now also reserves
  a 25% margin to avoid swamping the page cache.
- **Per-layer expert-read coalesce**: was packing all 3 fused-tensor
  reads into one task, which serialized them onto one IoPool worker
  and halved the effective parallelism. Reverted to one-task-per-fused-
  tensor; cross-task coalescing remains opt-in via
  `HYPURA_IOPOOL_MIN_BLOCK_SIZE`.

### Latent bug uncovered and fixed

- `total_physical_memory()` in `inference.rs` ignored
  `HYPURA_MEMORY_BUDGET_GB`. The placement solver was capping to 16 GB
  but the runtime `MemoryBudget::compute` was sizing the pool against
  the actual 30 GB. Pre-sprint, the 18-slot cap clipped this so the
  symptom was invisible; raising the cap exposed it. Now respects the
  cap at both layers.

## Open follow-ups (still worth doing)

1. **Per-slot generation counters** replacing `drain_io` (audit R2).
   This is the precondition to making pool-mode speculative prefetch
   default-on without the serialization regression.
2. **Sliding-window eviction beyond layer-index FIFO**: hint-aware
   eviction is in place but for forward-only MoE compute the FIFO
   choice is near-optimal; revisit if/when chunked/batched decoding
   exposes non-monotonic access patterns.
3. **`Mutex<Receiver>` swap to `crossbeam_channel`** to reduce IoPool
   worker wake-up contention. Low risk, likely small benefit at 4 workers.

## Raw logs

- `mixtral_b16_postopt_v[1-5].log` — successive iterations during the
  sprint validation.
- `mixtral_b16_postopt_32t.log` — final 32-token run.
- `olmoe_postopt_32t.log` — sanity check on a small MoE (no regression,
  43 tok/s in FullResident mode).
