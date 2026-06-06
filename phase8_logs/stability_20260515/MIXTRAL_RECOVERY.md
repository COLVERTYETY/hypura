# Mixtral Recovery Check (2026-05-15)

## Outcome

- Root cause identified for the 16-23 GB expert-streaming crash: router interception
  in `intercept_router_output()` dereferenced `tensor->data` directly from
  `eval_callback`, but that tensor can be backend-resident (SYCL buffer) in this
  placement regime.
- Fix applied: copy router tensor values to host with
  `ggml_backend_tensor_get()` before parsing expert IDs.
- Post-fix: Mixtral now runs without segfault in expert-streaming mode at 16 GB and 22 GB.

## Run Matrix

| Log | Mode | Crash | Gen tok/s | Prefill tok/s |
|---|---|---:|---:|---:|
| mixtral_run_b16_fa0.log | expert-streaming | yes | - | - |
| mixtral_run_b16_try1.log | expert-streaming | yes | - | - |
| mixtral_run_b18_fa0.log | expert-streaming | yes | - | - |
| mixtral_run_b20_fa0.log | expert-streaming | yes | - | - |
| mixtral_run_b22_fa0.log | expert-streaming | yes | - | - |
| mixtral_run_b23_fa1.log | expert-streaming | yes | - | - |
| mixtral_run_b22_fa0_postfix.log | expert-streaming | no | 0.30 | - |
| mixtral_run_b16_fa0_postfix.log | expert-streaming | no | 0.30 | - |
| mixtral_run_b16_postfix_repeat_1.log | expert-streaming | no | 0.30 | - |
| mixtral_run_b16_postfix_repeat_2.log | expert-streaming | no | 0.30 | - |
| mixtral_run_b16_postfix_repeat_3.log | expert-streaming | no | 0.30 | - |
| mixtral_run_b24_fa0.log | mostly-resident | no | 2.90 | - |
| mixtral_run_b24_fa1.log | mostly-resident | no | 2.70 | - |
| mixtral_run_b24_repeat_1.log | mostly-resident | no | 2.60 | - |
| mixtral_run_b24_repeat_2.log | mostly-resident | no | 3.00 | - |
| mixtral_run_b24_repeat_3.log | mostly-resident | no | 3.00 | - |
| mixtral_run_b24_repeat_4.log | mostly-resident | no | 3.00 | - |
| mixtral_run_b24_repeat_5.log | mostly-resident | no | 2.90 | - |
| mixtral_run_b28_fa1.log | resident | no | 3.10 | - |
| mixtral_bench_b24_fa0_r1.log | unknown | no | 2.50 | 6.10 |
| mixtral_bench_b24_fa0_r2.log | unknown | no | 2.20 | 7.50 |
| mixtral_bench_b24_fa1_r1.log | unknown | no | 2.00 | 5.60 |
| mixtral_bench_b24_fa1_r2.log | unknown | no | 2.50 | 6.70 |
| mixtral_bench_b24_repeat_1.log | unknown | no | 1.90 | 6.70 |
| mixtral_bench_b24_repeat_2.log | unknown | no | 3.00 | 6.00 |
| mixtral_bench_b24_repeat_3.log | unknown | no | 2.40 | 7.10 |
| mixtral_bench_b16_postfix_repeat_1.log | expert-streaming | no | 0.30 | 4.10 |
| mixtral_bench_b16_postfix_repeat_2.log | expert-streaming | no | 0.30 | 3.90 |

## Bench Aggregates @24 GB

- baseline repeats (n=3): avg 2.43 tok/s, min 1.90, max 3.00
- FA=0 (n=2): avg 2.35 tok/s
- FA=1 (n=2): avg 2.25 tok/s

## Remaining issue

- Crash is fixed, but expert-streaming throughput remains very low at 16-22 GB
  (~0.3 tok/s generation in current runs). Next step is performance-focused
  profiling of expert pool admission/eviction and I/O stall behavior.

## Low-budget profiling follow-up

- A dedicated low-budget profiling sweep is recorded in:
  `phase8_logs/stability_20260515/low_budget_profile/LOW_BUDGET_PROFILE.md`
- Key outcome: `HYPURA_IOPOOL_WORKERS=4` is the best runtime-only tuning among
  tested knobs on this hardware.
  - 16 GB baseline (2 workers): ~0.3 tok/s, wall ~36.0s, I/O stall ~28.5s
  - 16 GB tuned (4 workers): ~0.4 tok/s, wall ~30.0s, I/O stall ~22.3s
  - Similar win at 18-20 GB budgets (lower wall and lower stall with 4 workers)
- Knobs with no observed win in this sweep:
  - `HYPURA_IOPOOL_MIN_BLOCK_SIZE` (4/16/50 MB)
  - `HYPURA_CACHE_WARMING=on` (for this prompt length)
- Code-level optimization pass results are captured in:
  `phase8_logs/stability_20260515/low_budget_profile/LOW_BUDGET_CODE_OPT.md`
  - post-change default low-budget runs now start with 4 workers automatically
    in expert-streaming mode and show improved throughput/stall metrics vs the
    earlier 2-worker default baseline.
