# phase8_logs/

Empirical ledger for the substrate-vs-follow-up dividing line. Every
Track 2 measurement run lands here as `<label>_<timestamp>.json` so
the diagnosis loop (D2 verdict, D3 fix validation, F2 calibration,
D4 matrix) has a single source of truth.

## Schema

Each file is a `BenchmarkResult` from `cli/bench.rs`:

```jsonc
{
  "timestamp": "2026-05-13T...",
  "model": { "name": "...", "architecture": "...", "params": "...", "quant": "...", "size_gb": 30.9 },
  "hardware": { "cpu": "...", "ram_gb": 30.8, "gpu": "Intel Xe-LPG", "nvme_seq_gbps": 5.2 },
  "placement": { "gpu_gb": 1.1, "ram_gb": 14.9, "nvme_gb": 14.9 },
  "config": { "context": 2048, "max_tokens": 64, "n_gpu_layers": 33, "prompt": "..." },
  "baseline": null,
  "hypura": {
    "prompt_eval_ms": 12340.0,
    "tok_per_sec": 0.42,
    "tokens_generated": 64,
    "wall_time_ms": 152000.0,
    "streaming": {
      "nvme_bytes_read": 12345678901,
      "nvme_preads": 1024,
      "nvme_throughput_mbps_aggregate": 8.4,
      "nvme_pread_latency_us_mean": 1200,
      "nvme_pread_latency_us_max": 18000,
      "iopool_queue_depth_mean": 0.6,
      "iopool_queue_depth_max": 4,
      "pool_hit_rate": 0.29,
      "pool_admissions": 540,
      "pool_evictions": 538,
      "prefetch_lookahead_actual_mean": 1.8,
      "prefetch_ops_issued": 280,
      "prefetch_ops_wasted": 120
    }
  },
  "speedup": null
}
```

## How to capture an entry

```bash
# One of the three reference workloads (all need real GGUFs on disk):
HYPURA_MODEL_MIXTRAL=~/test-models/mixtral-8x7b-Q3_K_M.gguf \
    scripts/phase8_baseline.sh mixtral

HYPURA_MODEL_GEMMA4=~/test-models/gemma-2-27b-Q4_K_M.gguf \
    scripts/phase8_baseline.sh gemma4

HYPURA_MODEL_LLAMA70=~/test-models/llama-3.3-70b-Q4_K_M.gguf \
    scripts/phase8_baseline.sh llama70

# Or arbitrary label + model:
HYPURA_PHASE8_LABEL=mixtral_q3_d3fix_blocksize16M \
    cargo run --release --features cpu -- bench --max-tokens 64 ~/test-models/mixtral.gguf
```

`HYPURA_PHASE8_LABEL=foo` triggers an extra write to
`phase8_logs/foo.json` (the run also lands in `benchmarks/results/`
as before).

## Diagnosis cheat sheet (from the plan)

Given the streaming block above, the D2 verdict reads as follows:

| Signal | Interpretation |
|---|---|
| `pool_evictions / pool_admissions ≈ 1.0` | **Sizing bug**: pool is fully recycling on every admission. Raise pool slots (see D3 candidate fix in `MemoryBudget::pool_slots`). |
| `pool_evictions << pool_admissions` and `pool_hit_rate < 0.6` | **Policy bug**: pool is admitting cold experts and evicting hot ones. Fix ExpertPool admission to weight by `TensorRole` score. |
| `nvme_throughput_mbps_aggregate << 5200` and `iopool_queue_depth_mean < 1` | **Wrong block size**: workers are blocking on per-region preads smaller than the §5.5.1 50 MB saturation knee. Coalesce reads. |
| `iopool_queue_depth_max == HYPURA_IOPOOL_WORKERS` and throughput low | **Worker saturation**: parallelism limit hit; either raise workers (HYPURA_IOPOOL_WORKERS=4) or reduce per-pread work. |
| `prefetch_ops_wasted / prefetch_ops_issued > 0.5` | Co-activation predictor is over-fetching cold experts. Tune the predictor's confidence threshold. |

## Naming

Convention: `<workload>_<quant>_<phase>_<deviation>_<timestamp>.json`.
Examples:

- `mixtral_q3_phase2_baseline_20260513-130200.json` — upstream-faithful counters
- `mixtral_q3_phase4_d3_blocksize16M_intelumav1_20260513-180100.json` — fixed run

The `phase2_baseline` label is what D2 verdict reads to compare against.
