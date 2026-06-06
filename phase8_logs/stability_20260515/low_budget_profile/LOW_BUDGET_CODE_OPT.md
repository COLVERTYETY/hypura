# Low-Budget Code Optimization Addendum (2026-05-15)

## Change under test

- `intercept_router_output()`: read router tensor via `ggml_backend_tensor_get()` and only keep latest-token expert IDs for next-step prefetching.
- Expert-streaming default I/O workers: use full perf-core fan-out (clamped 2..4) instead of half-core default.

## Before/After (16 GB, run --max-tokens 8)

| Case | Workers | Gen tok/s | Prompt tok/s | Wall ms | I/O stall ms | Avg stall/layer ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 0.30 | 0.50 | 36014.3 | 28547.3 | 57.0 |
| workers4 | 4 | 0.40 | 0.60 | 30046.4 | 22313.1 | 44.5 |
| postcode_workers2_b16 | 2 | 0.30 | 0.40 | 40780.4 | 24853.0 | 47.5 |
| postcode_default_b16_r1 | 4 | 0.50 | 0.60 | 26264.7 | 18290.9 | 35.0 |
| postcode_default_b16_r2 | 4 | 0.50 | 0.60 | 26492.2 | 18494.3 | 35.4 |

## Net effect vs old baseline (workers=2)

- Generation tok/s: 0.30 -> 0.50 (66.7% higher)
- Prompt tok/s: 0.50 -> 0.60 (20.0%)
- Wall time: 36014.3 -> 26378.5 ms (26.8% faster)
- I/O stall: 28547.3 -> 18392.6 ms (35.6% lower)
- Avg layer stall: 57.0 -> 35.2 ms (38.2% lower)
