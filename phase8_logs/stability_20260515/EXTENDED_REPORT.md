# Stability/Performance Extended Run Report (2026-05-15)

## Teardown Soak

| Case | Completed cycles | Crash signatures |
|---|---:|---:|
| teardown_gemma_150.log | 150 | no |
| teardown_olmoe_80.log | 80 | no |

## Throughput Aggregates

| Group | N | Failures | Gen tok/s avg | min | max | p95 | Prompt tok/s avg | Wall s avg | Gen<12 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b16_olmoe | 15 | 0 | 15.67 | 10.10 | 17.80 | 17.80 | 78.04 | 13.51 | 4 |
| b16_granite | 15 | 0 | 20.55 | 13.20 | 23.30 | 21.80 | 149.14 | 9.22 | 0 |
| b16_gemma | 15 | 0 | 13.37 | 12.70 | 13.90 | 13.80 | 161.04 | 12.61 | 0 |
| budget_b8 | 5 | 0 | 17.68 | 17.20 | 18.10 | 18.10 | 87.02 | 11.62 | 0 |
| budget_b12 | 5 | 0 | 14.68 | 10.10 | 18.00 | 18.00 | 73.52 | 14.62 | 2 |
| budget_b16 | 5 | 0 | 16.06 | 10.10 | 17.80 | 17.80 | 78.58 | 13.32 | 1 |
| budget_b20 | 5 | 0 | 14.68 | 10.00 | 18.30 | 18.30 | 70.76 | 14.90 | 2 |
| fa0 | 8 | 0 | 12.50 | 7.30 | 15.20 | 15.20 | 81.64 | 15.85 | 3 |
| fa1 | 8 | 0 | 15.74 | 9.70 | 17.90 | 17.90 | 75.94 | 13.82 | 2 |
| fa1_cooldown | 6 | 0 | 16.80 | 16.60 | 17.10 | 17.10 | 89.02 | 12.38 | 0 |
| gemma4_b12 | 1 | 0 | 2.30 | 2.30 | 2.30 | 2.30 | 10.70 | 44.80 | 1 |
| gemma4_b16 | 1 | 0 | 3.70 | 3.70 | 3.70 | 3.70 | 14.30 | 27.40 | 1 |

## Observations

- Crash count remained zero across all extended runs in this directory.
- Teardown decode soak remained stable at 150 cycles (gemma) and 80 cycles (olmoe).
- OLMoE had intermittent low-throughput outliers in contiguous stress loops (gen ~7-11 tok/s), while cooldown-spaced runs were tightly clustered (16.6-17.1 tok/s).
- OLMoE flash-attention OFF reduced average generation throughput versus ON in steady-state windows.
- OLMoE budget sweep (8-20 GB) showed near-identical placement/perf bands, indicating current working set is below these caps.
- Gemma-4-26B spot checks improved at 16 GB vs 12 GB (generation 3.7 vs 2.3 tok/s in these runs).
