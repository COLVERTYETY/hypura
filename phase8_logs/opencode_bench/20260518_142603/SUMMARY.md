# Hypura × opencode Benchmark — 20260518_142603

**Model:** `Models`  
**Context:** 8192 tokens  
**KV reuse:** `HYPURA_KV_REUSE=on`

## Results (Layer 1: Direct Ollama API)

| Scenario | TTFT ms | Prefill tok/s | Decode tok/s | Wall s | Prompt tok | Gen tok |
|----------|--------:|--------------:|-------------:|-------:|-----------:|--------:|
| cold_short | 218.8 | 201.14 | 78.69 | 1.02 | 42 | 64 |
| cold_2k | 4760.3 | 206.50 | 48.99 | 7.37 | 981 | 128 |
| warm_continuation | 10.3 | 1090000000.00 | 47.75 | 1.34 | 981 | 64 |
| multi_turn | 863.3 | 1314.63 | 45.39 | 2.26 | 1121 | 64 |

## KV Reuse Summary

- **Cold 2K TTFT:** 4760.3 ms
- **Warm continuation TTFT:** 10.3 ms  
- **TTFT reduction (KV reuse):** 100%

A warm continuation should have TTFT ≈ first-decode-step latency (no prefill).  
If warm_continuation TTFT ≈ cold_2k TTFT, KV reuse is not active or the prompts differ.

## Interpretation

| Metric | Good | Needs work |
|--------|------|-----------|
| Cold 2K TTFT | < 5 s (small model) / < 120 s (Mixtral) | > 300 s |
| Decode tok/s | > 5 (small) / > 1 (Mixtral streaming) | < 0.5 |
| KV reuse TTFT reduction | > 80% on warm turn | < 20% |

## Raw data

See `results.jsonl` for full JSON records.  
Serve log: `serve.log` (if started by this script).
