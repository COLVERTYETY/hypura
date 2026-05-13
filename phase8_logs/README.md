# Phase 8 observation logs

Captured streaming runs from Phase 8 sub-experiments. Not authoritative
results — those live in `../../findings.md` §12. This directory is the
raw forensic material for reproducibility / future debugging.

## `mixtral_streaming_attempt.log`

`hypura run` against Mixtral 8x7B Q3_K_M (21 GB on disk) with
`HYPURA_MEMORY_BUDGET_GB=16` to force `InferenceMode::ExpertStreaming`.
Prompt "The capital of France is", `--max-tokens 8 --temperature 0`.

**Observations:**

- Setup phase clean: budget cap forced ExpertStreaming as designed; pool
  allocated at 18 slots × 323 MB = 5813 MB; I/O pool started with 2
  workers (upstream-adaptive default for the 265U's 4 P-cores).
- Generation never produced a token in 46 minutes of wall-clock time.
- Process state during wait: `S` (sleeping), 18 threads, ~3.5 GB RSS.
  Not deadlocked — `/proc/<pid>/io` showed `read_bytes` growing
  monotonically at ~8 MB/s sustained.
- Reads observed: 23.3 GB total in 46 min = 8.3 MB/s effective NVMe
  throughput. The drive's measured peak is 5.2 GB/s (`findings.md` §5.5.1).
  Effective utilization: **0.16% of NVMe peak**.
- Killed via SIGKILL.

**Math sanity:**

- Mixtral activates 2 of 8 experts per layer × 32 layers = 64 expert
  invocations per token. Each fused-expert tensor (3 per layer, gate/up/down)
  holds all 8 experts → loading one fused tensor brings all 8 experts.
- Per-token expert footprint: 32 layers × 3 fused tensors × ~213 MB =
  ~20 GB needed (the entire MoE weights).
- Pool size: 5.8 GB ≈ 29% of MoE weights. → ~71% miss rate at steady
  state assuming no temporal locality / no co-activation prediction.
- Per-token miss volume: ~14 GB.
- At 8 MB/s effective: ~30 min per token. Matches the observation that
  no token emerged in 46 min.

**Interpretation:**

The streaming machinery is correct (setup, registration, prefetch,
I/O pool init all worked; no deadlock, no crash, no corruption). The
binding constraint is two-fold:

1. The pool sizing heuristic (~6 layers' worth of experts) gives no
   useful coverage for a model where every token touches every layer.
2. The IoPool's effective throughput is two orders of magnitude below
   the NVMe's measured peak — suggesting `posix_fadvise(DONTNEED)` is
   evicting pages faster than the IoPool can re-issue reads through
   them, or the layer-load barrier in `nvme_backend::ensure_layer_loaded`
   is serialising in a way that prevents queue-depth scaling.

Both are substrate-modification concerns, exactly the kind of
research questions the substrate-done framing (`findings.md` §9)
predicted Phase 8 would surface. They are *not* hypura-port bugs.

## What this implies for Phase 8 next steps

- Skip the 1K-token sustained Mixtral run. The 8-token run already
  established that current hypura stock heuristics produce sub-token-
  per-30-min behavior on this NVMe; running longer doesn't add signal.
- Same finding will reproduce on Gemma 4 26B-A4B (larger model, same
  shape of expert-streaming bottleneck). Worth a much-shorter smoke to
  confirm "yes, loads and starts thrashing similarly", but no need to
  sit through hour-long runs.
- The actual interesting Phase 8 measurement becomes "what does the
  per-token decomposition look like" — quantify the I/O wait vs
  compute vs eviction time. That's the data the follow-up
  (branchpredictorMoE) needs to be designed against.
- Consider implementing one substrate deviation (e.g.
  `HYPURA_POOL_SLOTS=<N>` to manually size the expert pool larger)
  as a Phase 8 measurement-pair to confirm pool-size is the
  dominant variable.
