# Intel Port Phase-0 Baseline (roadmap v0.4 §4)

Stock-llama.cpp baselines on Arrow Lake-U (Core Ultra 7 265U, Ubuntu 24.04,
kernel 6.17, oneAPI 2025.3.2 / DPC++ 2026.0.0). Captured before any hypura
code is exercised — these are the numbers Phase 6/7/8 hypura runs are
compared against (functional identity, not perf gates).

## Build artifacts

| Backend | Build dir | cmake flags |
|---|---|---|
| CPU + MKL BLAS | `~/.local/hypura-build/llamacpp-cpu/` | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx` |
| SYCL (Level Zero / iGPU) | `~/.local/hypura-build/llamacpp-sycl/` | `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx` |

llama.cpp commit: `66c4f9ded` (build 8701).

## Environment pins

- `MKL_THREADING_LAYER=TBB` for CPU runs (matches build-time linkage to
  `libmkl_tbb_thread`; avoids OMP/TBB conflict with the SYCL backend if both
  are loaded in the same shell session).
- `ONEAPI_DEVICE_SELECTOR=level_zero:0` for SYCL runs.
- `source /opt/intel/oneapi/setvars.sh` before any run.

## Models

| Model | Path | SHA-256 |
|---|---|---|
| Gemma 3 1B IT Q4_K_M (Unsloth) | `~/.local/hypura-build/models/gemma-3-1b-it-Q4_K_M.gguf` | (see `sha256sum`) |
| Granite-3.0 1B A400M Instruct Q4_K_M (QuantFactory) | `~/.local/hypura-build/models/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf` | `9571b5fc9676ebb59def3377dc848584463fb7f09ed59ebbff3b9f72fd7bd38a` |

Download URLs:

- Gemma: `https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf`
- Granite: `https://huggingface.co/QuantFactory/granite-3.0-1b-a400m-instruct-GGUF/resolve/main/granite-3.0-1b-a400m-instruct.Q4_K_M.gguf`

## Invocation

```bash
./bin/llama-bench -m <model.gguf> -p 256 -n 256 -r 5
```

Repeats per cell: 5; figures below are llama-bench's mean ± stddev.

## Results (4-cell matrix)

| Model | Backend | Prefill (pp256) tok/s | Decode (tg256) tok/s | Notes |
|---|---|---|---|---|
| Gemma 3 1B Q4_K_M | CPU+MKL  | 124.08 ± 25.69 | **22.02 ± 1.14** | 2 threads (llama-bench default), MKL BLAS |
| Gemma 3 1B Q4_K_M | SYCL/iGPU | 358.35 ± 60.25 | **11.79 ± 0.12** | ngl=99, all layers on iGPU |
| Granite-3.0 1B A400M Q4_K_M | CPU+MKL  | 217.05 ± 8.15  | **68.55 ± 0.78** | MoE; CPU path handles experts cleanly |
| Granite-3.0 1B A400M Q4_K_M | SYCL/iGPU | **FAIL** | **FAIL** | `GGML_ASSERT(block_num_y % num_subgroups == 0) failed` at `ggml/src/ggml-sycl/mmvq.cpp:847` — upstream llama.cpp SYCL MoE MMVQ kernel does not currently support GraniteMoE expert shapes |

### Observations (informational, not gates)

- **Decode CPU > SYCL on Gemma 3 1B**: 22.0 vs 11.8 tok/s — about 1.9× CPU
  advantage. Consistent with the v0.4 §0 hypothesis that SGEMV decode on
  Arrow Lake-U Xe-LPG underutilises the 64 EUs, though the gap is far
  narrower than the 34× PyTorch-era number that motivated the pivot.
- **Prefill SYCL > CPU on Gemma 3 1B**: 358 vs 124 tok/s — about 2.9× SYCL
  advantage. Large-batch GEMM is where the iGPU actually pulls ahead, as
  expected.
- **GraniteMoE SYCL gap is real, not theoretical.** The upstream llama.cpp
  SYCL backend hits a hard assert on this model class; until that's patched
  upstream, the hypura SYCL path will also be limited to non-MoE models.
  This is a finding worth surfacing in Phase 9 synthesis.

## Phase 2 result — hypura CPU backend identity (roadmap v0.4 §6)

Full-resident Gemma 3 1B Q4_K_M, greedy decode (`--temperature 0`, n=32),
hypura `intel-port` commit at time of test vs stock `llama-simple` from
the same llama.cpp commit (`66c4f9ded`).

Prompt: `"The capital of France is"`

Both runtimes produce the byte-identical 32-token continuation:

```
 Paris.

The largest city in the world by population is Tokyo.

The most popular language in the world is English.

The most expensive country in the
```

Self-consistency: 3 hypura runs at `--temperature 0` are byte-identical
(only timing lines differ).

Throughput context (informational, not a gate):

| Runtime | Gemma 3 1B Q4_K_M decode (single greedy run) |
|---|---|
| stock `llama-bench` (CPU+MKL, 2 threads, tg256) | 22.0 ± 1.1 tok/s |
| hypura `run --temperature 0` (CPU, full-resident, 32 tokens) | ~42 tok/s |

The hypura number is higher because llama-bench is pinned at 2 threads
by default while hypura's inference path follows llama.cpp's default
thread heuristic; not a fair side-by-side. Phase 6 will redo this under
matched thread settings.

### Phase 2 gate status

- Custom buffer type compiles and links on Linux CPU: yes.
- Forward pass runs end-to-end through the real `hypura_buft`: yes.
- Greedy output matches stock llama.cpp CPU byte-for-byte on the test
  prompt: yes.

## Status vs v0.4 §4 gate

- Stock llama.cpp builds and runs with both backends: yes.
- Four baseline numbers recorded: 3/4 numerical, 1/4 documented failure
  (counted as data, per roadmap "measure and report, not measure and judge").
