# Intel Port Toolchain

Pinned environment for the Linux + Intel iGPU port of hypura. Update this file
whenever a component is installed, upgraded, or verified.

## Reference machine

- **CPU:** Intel Core Ultra 7 265U (Arrow Lake-U)
- **iGPU:** Intel Graphics (Xe-LPG), PCI `00:02.0`, `/dev/dri/renderD128`
- **Kernel:** `6.17.0-1012-oem`
- **Distro:** Ubuntu 24.04.4 LTS (noble)
- **DRM drivers loaded:** `xe`, `i915`

## Toolchain (to be filled in as installed)

| Component | Version | Notes |
|---|---|---|
| GCC | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) | system default |
| CMake | 3.28.3 | |
| rustup / rustc / cargo | rustc 1.95.0 / cargo 1.95.0 | installed via rustup, stable, minimal profile |
| Intel oneAPI Base Toolkit (`intel-basekit`) | 2025.3.2-19 (DPC++ compiler 2026.0.0) | provides `icx`, `icpx`, MKL, `sycl-ls`. Source `/opt/intel/oneapi/setvars.sh` |
| Level Zero loader (`libze1`, `libze-dev`) | 1.17.44.0-1022~24.04 | |
| Intel Level Zero GPU runtime (`intel-level-zero-gpu`) | 1.3.29735.27-914~24.04 | NEO 24.39 — Arrow Lake-U works out of the `repositories.intel.com/gpu/ubuntu noble` repo |
| Intel OpenCL ICD (`intel-opencl-icd`) | 24.39.31294.20-1032~24.04 | |

## `sycl-ls` output (verified)

```
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Graphics [0x7d41] 12.70.0 [1.3.29735+27]
[opencl:cpu][opencl:0] Intel(R) OpenCL, Intel(R) Core(TM) Ultra 7 265U OpenCL 3.0
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Graphics [0x7d41] OpenCL 3.0 NEO  [24.39.31294]
```

Device ID `0x7d41` = Arrow Lake-U Xe-LPG iGPU.

## Environment setup (every build session)

```bash
source /opt/intel/oneapi/setvars.sh
export ONEAPI_DEVICE_SELECTOR=level_zero:0
```

User must be in the `render` group to open `/dev/dri/renderD128` without root.

## Verification commands

```bash
sycl-ls                 # expect [level_zero:gpu] entry for Arrow Lake-U
icpx --version
cargo --version
```

## Phase 0 baseline (stock llama.cpp SYCL on Gemma 3 1B Q4_K_M)

| Metric | Value |
|---|---|
| llama.cpp commit | `66c4f9ded` (build 8701) |
| Model | `gemma-3-1b-it-Q4_K_M.gguf` (Unsloth, 762.49 MiB, ngl=99) |
| Prompt-eval (pp64) | 85.48 ± 21.72 tok/s |
| Token-gen (tg128) | **10.95 ± 0.21 tok/s** (Phase 0 gate ≥ 5 ✓) |
| Tool | `llama-bench -p 64 -n 128 -r 3`, build dir `~/.local/hypura-build/llamacpp-sycl` |
| Notes | `ext_intel_free_memory` warning is benign; would resolve with `ZES_ENABLE_SYSMAN=1`. `llama-cli` was renamed to `llama-completion` upstream. |

## Build directory

Out-of-tree builds live under `~/.local/hypura-build/` to keep the source tree
clean.
