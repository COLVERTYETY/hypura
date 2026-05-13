# Prefill / Decode Sweep — OLMoE + Gemma-4 on Arrow Lake-U

32 ledger entries in `phase8_logs/matrix/{olmoe,gemma4}_ctx*_max*.json`.
Protocol: `HYPURA_PLACEMENT_MODEL=intel_uma HYPURA_MEMORY_BUDGET_GB=16
HYPURA_PRETOUCH=on`, synthetic prompt of `ctx/2` tokens (approximately,
varies ±10% by tokenizer). Captured 2026-05-13 post Phase A+B.

**Prompt-token counts (approximate, from `ctx/2`):**

| ctx | prompt_tokens (target) |
|---|---|
| 512  | 256  |
| 2048 | 1024 |
| 4096 | 2048 |
| 8192 | 4096 |

## OLMoE-1B-7B-0924-Instruct Q4 (3.9 GB, SparseMoeMmap mode)

### Decode tok/s

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | **40.7** | 38.5 | 38.0 | (KV-exhaust) |
| 2048 | 31.5 | 31.2 | 27.5 | 26.7 |
| 4096 | 20.8 | 20.4 | 20.7 | 19.7 |
| 8192 | 12.9 | 13.3 | 12.1 | 10.8 |

### Prefill tok/s (= prompt_tokens / prompt_eval_seconds)

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | 130 | 125 | 119 | — |
| 2048 | 115 | 115 | 102 | 100 |
| 4096 | 98  | 98  | 96  | 96  |
| 8192 | 90  | 100 | 91  | 75  |

### Wall time (s)

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | 4.7  | 5.5  | 9.0  | — |
| 2048 | 10.2 | 13.2 | 19.6 | 29.7 |
| 4096 | 22.7 | 27.5 | 34.0 | 47.6 |
| 8192 | 48.3 | 51.2 | 66.8 | 102.6 |

**Key observations (OLMoE):**

- **Decode drops 3.5×** from ctx=512 (38-41 tok/s) to ctx=8192 (11-13 tok/s). KV-cache cost grows roughly linearly with ctx; decode is bandwidth-bound on KV reads.
- **Prefill is roughly constant** at ~100 tok/s across ctx. Prefill is compute-bound (batch matmul), not KV-bound.
- **Prefill/decode ratio** at ctx=512: ~3.3×; at ctx=8192: ~8×. Long-context workloads spend proportionally more time in prefill.
- **ctx=512 max=512 fails** — KV cache needs to hold prompt (256) + generation (512) = 768 tokens > ctx limit. Placement solver accepts but generation aborts.

## Gemma 4 26B-A4B Q4 (15.8 GB, SparseMoeMmap mode, b=16)

### Decode tok/s

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | **7.6** | 7.4 | 7.3 | (KV-exhaust) |
| 2048 | 6.3 | 6.5 | 6.2 | 6.5 |
| 4096 | 6.2 | 6.2 | 5.5 | 5.7 |
| 8192 | 4.8 | 4.7 | 4.6 | 4.6 |

### Prefill tok/s

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | 25 | 27 | 25 | — |
| 2048 | 27 | 28 | 28 | 28 |
| 4096 | 32 | 32 | 31 | 29 |
| 8192 | 29 | 32 | 30 | 32 |

### Wall time (s)

|  ctx \ max | 32 | 128 | 256 | 512 |
|---|---|---|---|---|
| 512  | 21.9 | 29.4 | 46.9 | — |
| 2048 | 45.1 | 57.5 | 79.2 | 117.0 |
| 4096 | 70.6 | 86.5 | 114.4 | 163.5 |
| 8192 | 148.2 | 157.9 | 194.6 | 242.2 |

**Key observations (Gemma 4):**

- **Decode drops 1.6×** from ctx=512 (7.3-7.6 tok/s) to ctx=8192 (4.6-4.8 tok/s). Less dramatic than OLMoE's 3.5× because Gemma-4 was already much slower at ctx=512, so the KV-cost fraction is smaller relative to total compute.
- **Prefill is ~30 tok/s across the board** — compute-bound, ctx-insensitive.
- **Prefill/decode ratio** at ctx=512: ~4×; at ctx=8192: ~6.5×. Same pattern as OLMoE.
- **Wall-time dominated by prefill** at long ctx: at ctx=8192 max=32, ~95% of wall is prefill (140s / 148s).

## Cross-model comparison

| Metric | OLMoE 3.9 GB | Gemma 4 15.8 GB | Ratio |
|---|---|---|---|
| Decode @ ctx=512 | 38-41 | 7.3-7.6 | 5.3× |
| Decode @ ctx=8192 | 11-13 | 4.6-4.8 | 2.7× |
| Prefill @ ctx=512 | ~125 | ~25 | 5.0× |
| Prefill @ ctx=8192 | ~90 | ~30 | 3.0× |

Larger model narrows the gap at long context — Gemma-4 is more
compute-dense per token, so the KV-cache cost is a smaller fraction
of its decode time.

## Practical workload guidance

| Workload | Recommended ctx | Recommended max | OLMoE wall | Gemma-4 wall |
|---|---|---|---|---|
| Chat (Q&A short turn) | 2048 | 256 | 19.6 s | 79 s |
| Long-context chat | 4096 | 128 | 27.5 s | 86 s |
| Code completion (snippet) | 1024 | 128 | ~9 s | ~45 s |
| Summarisation | 4096 | 256 | 34 s | 114 s |
| RAG (long prompt, short answer) | 8192 | 64 | ~50 s | ~155 s |

OLMoE is the right pick for any **interactive** workload up to
ctx=4096. Gemma-4 wins on quality-per-byte but at sub-interactive
latencies for long-context.

## Notes on methodology

- Prompt token counts above are computed as `ctx / 2` (the value
  passed to `--prompt-tokens`). Actual tokenization varies by ±10%
  depending on the model's BPE vocab. Numbers in the prefill tok/s
  tables divide the request count by the measured `prompt_eval_ms`.
  A later commit landed actual `prompt_tokens` in the bench JSON for
  future runs.
- KV-exhaustion cells (`ctx=512 max=512`) fail because prompt + gen
  exceeds ctx capacity (256 + 512 + 8 reserve = 776 > 512). As of
  §15.7 (commit landing this fix), `hypura bench` refuses these
  configurations up-front with an actionable error and remediation
  hints; `--force` overrides to capture the runtime failure mode
  (llama.cpp's `KV cache full` error during decode). The original
  "silent failure" was actually the sweep script's `grep | tail`
  hiding the underlying error; the preflight now makes the refusal
  unmissable before any compute starts.
- All runs used `intel_uma` cost model + `HYPURA_PRETOUCH=on` (the
  Phase B1 default) so first-token cold-start cost is partially
  mitigated.
