# Mixtral Low-Budget Profiling Report (2026-05-15)

## Objective

- Profile expert-streaming low-budget runs and identify runtime tuning that reduces I/O stall and improves generation throughput.

## Config Sweep (16 GB)

| Config | Workers | Gen tok/s | Prompt tok/s | Wall ms | I/O stall ms | I/O stall % | Avg stall/layer ms | I/O GB/s | Crash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 0.3 | 0.5 | 36014.3 | 28547.3 | 79.3 | 57.0 | 2.5 | no |
| workers1 | 1 | 0.3 | 0.4 | 45510.7 | 37899.5 | 83.3 | 75.6 | 2.8 | no |
| workers2 | 2 | 0.3 | 0.5 | 36605.4 | 28945.3 | 79.1 | 57.8 | 2.5 | no |
| workers4 | 4 | 0.4 | 0.6 | 30046.4 | 22313.1 | 74.3 | 44.5 | 2.0 | no |
| w2_blk4m | 2 | 0.3 | 0.4 | 40150.4 | 32395.8 | 80.7 | 64.7 | 2.2 | no |
| w2_blk16m | 2 | 0.3 | 0.5 | 39650.1 | 29443.7 | 74.3 | 58.8 | 2.5 | no |
| w2_blk50m | 2 | 0.3 | 0.4 | 40161.4 | 29223.4 | 72.8 | 58.3 | 2.5 | no |
| w2_warm | 2 | 0.3 | 0.5 | 36554.2 | 28905.1 | 79.1 | 57.7 | 2.5 | no |
| w2_warm_blk16m | 2 | 0.3 | 0.5 | 36809.3 | 29085.0 | 79.0 | 58.1 | 2.5 | no |

## Budget Cross-Check (Workers 2 vs 4)

| Config | Workers | Gen tok/s | Wall ms | I/O stall ms | I/O stall % | Avg stall/layer ms |
|---|---:|---:|---:|---:|---:|---:|
| b18_w2 | 2 | 0.3 | 39245.5 | 29149.5 | 74.3 | 58.2 |
| b18_w4 | 4 | 0.4 | 34782.3 | 25513.5 | 73.4 | 50.9 |
| b20_w2 | 2 | 0.3 | 37988.4 | 29978.7 | 78.9 | 59.8 |
| b20_w4 | 4 | 0.4 | 33890.6 | 22829.1 | 67.4 | 45.6 |

## Findings

- All profiled configs were stable (no crash signatures).
- `workers=4` is consistently best in low-budget expert-streaming: lower wall time, lower per-layer stall, and higher generation tok/s vs 1-2 workers.
- Coalescing (`HYPURA_IOPOOL_MIN_BLOCK_SIZE`) did not help in this setup; 4 MB and 16-50 MB blocks were slower than plain workers=2 baseline.
- Cache warming (`HYPURA_CACHE_WARMING=on`) had negligible impact at 16 GB for this prompt length.
- Best generation throughput in this sweep: `b18_w4` at 0.4 tok/s.
- Best wall time in this sweep: `workers4` at 30046.4 ms.

## Recommended Runtime Profile (low budget)

- `HYPURA_MEMORY_BUDGET_GB=16` (or 18/20)
- `HYPURA_IOPOOL_WORKERS=4`
- `HYPURA_FORCE_SINGLE_WORKER=0`
- leave `HYPURA_IOPOOL_MIN_BLOCK_SIZE` unset
- leave `HYPURA_CACHE_WARMING` unset/off
