# Hypura × opencode Benchmark — 20260518_142622

**Model:** `Models`  
**Context:** 8192 tokens  
**KV reuse:** `HYPURA_KV_REUSE=off`

## Results (Layer 1: Direct Ollama API)

| Scenario | TTFT ms | Prefill tok/s | Decode tok/s | Wall s | Prompt tok | Gen tok |
|----------|--------:|--------------:|-------------:|-------:|-----------:|--------:|
| cold_short | 218.5 | 201.32 | 79.35 | 1.02 | 42 | 64 |
| cold_2k | 4960.2 | 198.20 | 50.09 | 7.51 | 981 | 128 |
| warm_continuation | 9.4 | 777954004.76 | 47.37 | 1.35 | 981 | 64 |
| multi_turn | 902.5 | 1255.95 | 42.45 | 2.40 | 1121 | 64 |

## KV Reuse Summary

- **Cold 2K TTFT:** 4960.2 ms
- **Warm continuation TTFT:** 9.4 ms  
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
