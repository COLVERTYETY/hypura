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
export ONEAPI_DEVICE_SELECTOR=level_zero:0   # SYCL runs
export MKL_THREADING_LAYER=TBB               # CPU runs; matches mkl_tbb_thread link
```

User must be in the `render` group to open `/dev/dri/renderD128` without root.

## Backend feature split (roadmap v0.4 §5)

Linux builds pick exactly one backend at compile time via mutually
exclusive cargo features:

```bash
cargo build --release --no-default-features --features cpu    # MKL BLAS path
cargo build --release --no-default-features --features sycl   # iGPU / Level Zero path
```

`default = ["cpu"]`. Mutual exclusion is enforced by `compile_error!` in
`hypura-sys/src/lib.rs`. macOS ignores both features and uses Metal.

## Out-of-tree build directories

- `~/.local/hypura-build/llamacpp-cpu/` — stock llama.cpp with
  `GGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp`.
- `~/.local/hypura-build/llamacpp-sycl/` — stock llama.cpp with
  `GGML_SYCL=ON -DGGML_SYCL_F16=ON`.
- `~/.local/hypura-build/models/` — Gemma 3 1B Q4_K_M (Unsloth),
  Granite-3.0 1B A400M Q4_K_M (QuantFactory).

## Verification commands

```bash
sycl-ls                 # expect [level_zero:gpu] entry for Arrow Lake-U
icpx --version
cargo --version
```

## Phase 0 baselines

See [INTEL_PORT_BASELINE.md](INTEL_PORT_BASELINE.md) for the full v0.4
4-cell baseline matrix (CPU + SYCL × Gemma 3 1B + Granite-3.0 1B A400M).

## Build directory

Out-of-tree builds live under `~/.local/hypura-build/` to keep the source tree
clean.
