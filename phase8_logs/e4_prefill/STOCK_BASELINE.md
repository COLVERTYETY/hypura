# Stock llama.cpp baseline — Mixtral on Arrow Lake-U

## Method

```bash
LIBS=.../hypura-sys-.../out/build/bin
LD_LIBRARY_PATH=$LIBS:$LD_LIBRARY_PATH $LIBS/llama-bench \
    -m /home/nstas/.local/hypura-build/models/mixtral.gguf \
    -p 2048 -n 0 -t 4 -r 1 --mmap 1     # prefill ceiling
$LIBS/llama-bench -m ... -p 0 -n 128 -t 4 -r 1 --mmap 1     # decode ceiling
```

Build: `66c4f9ded (8701)` (the version vendored in `hypura/vendor/llama.cpp`).
Backend: BLAS (Intel MKL via `GGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp`).
Threads: 4 (matches Arrow Lake-U P-core count).
Memory: ~32 GB host RAM, model fits via mmap with no streaming.

## Result

| Test                | Stock llama.cpp | Hypura at 16 GB budget |
|---------------------|----------------:|-----------------------:|
| pp2048 (prefill)    |    **6.14 tok/s** | **6.5 tok/s**          |
| tg128 (decode)      |    **5.07 tok/s** | **1.0 tok/s**          |

## Interpretation — E4 hypothesis is partly falsified

The E4 plan was framed as "prefill is the dominant wall cost; fix
prefill." The stock baseline shows that **prefill is at the hardware
ceiling** on this 4-perf-core box for Mixtral 8x7B Q3_K_M. Hypura
already does as well as stock on prefill (despite operating under a
16 GB budget vs. stock's unconstrained 32 GB). There is no
framework-level prefill optimisation that gets us past ~6 tok/s on
this model + hardware.

The real leverage is **decode**: stock 5.07 vs Hypura 1.0 = **5x gap**.
On a long-context opencode workload (2K prefill + 1K decode):

- Stock total: 2048/6.14 + 1024/5.07 = 333s + 202s = **9 min**
- Hypura current: 2048/6.5 + 1024/1.0 = 315s + 1024s = **22 min**
- Hypura if decode reached stock: 315s + 202s = **9 min**

Closing the decode gap saves ~13 minutes per 2K+1K opencode interaction.
That is the actual prize.

## What this changes in the E4 plan

- **E4.0 (instrumentation):** still needed; gives us per-batch and
  per-token visibility regardless of which phase we optimise.
- **E4.1 (compute-ceiling test):** the stock baseline IS the compute
  ceiling. We don't need a separate measurement run. Done implicitly.
- **E4.2 Mode 1 (resident MoE):** still the right experiment, but
  the expected payoff shifts from "10x prefill" to "5x decode."
  Decode at 1.0 tok/s is bottlenecked by pool churn (each decode
  token reloads 26 of 32 layers; resident MoE eliminates the reloads).
  Mode 1 should close most of the 5x decode gap.
- **E4.3 (larger n_batch):** affects prefill only; at the ceiling
  already. Low priority unless E4.2 Mode 1 frees enough RAM that
  KV-buffer headroom for n_batch=2048 becomes viable.
- **E4.4 (skip predict-load):** prefill-targeted, marginal at the
  ceiling. Still worth landing because it removes a known correctness
  hazard (see CORRECTNESS_AUDIT.md) and may help on cold-cache runs.
- **E4.5 (eager router probe):** still future-deferred; orthogonal
  to the decode gap.

## The bigger framing

Hypura's claim has always been "run models bigger than RAM." That
claim still holds; we run Mixtral at 16 GB while stock needs ~28 GB
to mmap it. But for sub-RAM models, stock will always be a hard
ceiling we cannot meaningfully exceed (the only ways to beat stock
on the same hardware are: better quantisation, speculative decoding,
KV-cache reuse across requests, or moving to a model that fits in a
hotter tier — none of which are Hypura-specific).

For opencode UX on Mixtral 8x7B specifically: the right strategy
might be to (a) recommend a smaller model when memory allows, OR
(b) invest in cross-request KV caching so 2K prefill is paid once
per session rather than per prompt.

## Raw logs

- `stock_llama_bench_mixtral.log` — pp2048 (run took 676 seconds wall
  for the prefill measurement including model load).
- `stock_llama_bench_mixtral_decode.log` — tg128 (much shorter wall;
  model was already page-cached from the previous run).
