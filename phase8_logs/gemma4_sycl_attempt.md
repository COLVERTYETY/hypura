# Phase 8d — Gemma 4 26B-A4B SYCL streaming attempt

## Empirical result: upstream SYCL bug blocks Gemma 4 on iGPU

| Configuration | Decode tok/s | Output quality |
|---|---|---|
| **stock** `llama-bench` CPU+MKL, 2 threads | 6.70 ± 0.11 | coherent (reference) |
| stock `llama-bench` SYCL, ngl=0 | 6.73 | coherent (SYCL backend falls back to CPU) |
| stock `llama-bench` SYCL, ngl=8 | 5.82 | coherent (8 layers iGPU) |
| stock `llama-bench` SYCL, ngl=31 | 3.98 | **garbage** |
| stock `llama-simple` SYCL, ngl=31 | — | **garbage**: `"whole. L de forma-ak록-ak-ak-ak..."` |
| hypura SYCL (SparseMoeMmap, default) | 3.6 | **garbage** (identical to stock SYCL ngl=31) |
| hypura CPU (SparseMoeMmap, default) | **8.4 sustained** | **coherent** (see `gemma4_observations.md`) |

## Diagnosis

Stock SYCL with all 31 layers offloaded to the iGPU produces incoherent
output on Gemma 4 26B-A4B. The same broken output appears identically in
hypura SYCL — both are using the same `libggml-sycl.so` against the same
model. This is the **third major upstream llama.cpp SYCL bug** we've
surfaced on Arrow Lake-U during this port:

1. **Phase 0:** `mmvq.cpp:847` assert on GraniteMoE expert shapes (32×top-8).
2. **FP-divergence investigation:** `llama-perplexity` NaN logits on Gemma's iSWA + fp16.
3. **Phase 8d (this finding):** garbage output on Gemma 4 26B-A4B at high `ngl`.

Workaround paths for each, in order of cost:

| Bug | Workaround on this hardware |
|---|---|
| GraniteMoE assert | none; SYCL backend doesn't run this model class |
| iSWA NaN logits | use CPU for PPL validation; SYCL works fine for inference (no NaN in non-perplexity paths) |
| Gemma 4 garbage at high ngl | route Gemma 4 to CPU backend; SYCL ngl=0 / ngl=8 work correctly |

## SYCL Phase 8 verdict per the plan's decision flow

Plan's gate (`phase8-expert-streaming-exercise` Step 6):

> If either question turns up a blocker, document, ship CPU-only Phase 8,
> treat SYCL USM port as Phase 9-or-later.

The second of the plan's two empirical questions:

> Does Gemma 4's 128-expert layout hit a SYCL MoE kernel assert?

Outcome: **no assert, but the math is broken** — silent computational
incorrectness, which is strictly worse than an assert (you can build on
top of asserts; you can't build on top of "produces wrong logits but
returns").

The first question (does `is_host=true` `hypura_buft.c` work for SYCL
streaming) is moot for Gemma 4 because hypura routes it to
`SparseMoeMmap`, which doesn't use the custom buft.

**Decision: ship CPU-only Phase 8 per the time-box.** SYCL USM port is
not entered. The SYCL backend remains validated for full-resident dense
models (Gemma 3 1B/4B per Phases 6/7), which is the same posture we held
going into Phase 8.

## Implications for the Phase 9 writeup

For the production-readiness recommendation, on Arrow Lake-U class
hardware:

- **CPU+MKL backend is the recommended production target for MoE
  workloads.** Gemma 4 26B-A4B runs at 8.4 tok/s sustained, coherent
  output, no teardown crash, survives `serve` semantics, beats stock
  llama-bench by 25%.
- **SYCL/iGPU backend is the recommended target for dense models that
  fit fully on the iGPU**, where it wins prefill by ~2.9× (Phase 0).
  Recommended `ngl` cap is conservative: large-ngl on Gemma 4 26B-A4B
  triggers the upstream broken-output path.
- The follow-up project that would change this picture is **upstream
  llama.cpp patches for Arrow Lake-U SYCL kernels**, not anything in
  the hypura layer.

These three upstream bugs together suggest Arrow Lake-U's Xe-LPG is
under-tested in stock llama.cpp; a deployment story that targets this
hardware specifically should either fund upstream fixes or stay
CPU-side on this hardware until Intel's compute runtime catches up.
