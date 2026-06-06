# Hypura × opencode Benchmark — 20260518_142929

**Model:** `Models`  
**Context:** 8192 tokens  
**KV reuse:** `HYPURA_KV_REUSE=off`

## Results (Layer 1: Direct Ollama API)

| Scenario | TTFT ms | Prefill tok/s | Decode tok/s | Wall s | Prompt tok | Gen tok |
|----------|--------:|--------------:|-------------:|-------:|-----------:|--------:|
| cold_short | 269.5 | 161.42 | 82.61 | 1.04 | 42 | 64 |
| cold_2k | 4832.4 | 203.44 | 50.31 | 7.38 | 981 | 128 |
| warm_continuation | 4986.6 | 197.17 | 48.52 | 6.31 | 981 | 64 |
| multi_turn | 6041.8 | 185.50 | 46.22 | 7.43 | 1119 | 64 |

## KV Reuse Summary

- **Cold 2K TTFT:** 4832.4 ms
- **Warm continuation TTFT:** 4986.6 ms  
- **TTFT reduction (KV reuse):** -3%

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
