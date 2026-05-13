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
| CMake | TBD | `cmake --version` |
| rustup / rustc / cargo | TBD | install via rustup, stable channel |
| Intel oneAPI Base Toolkit (`intel-basekit`) | TBD | provides `icx`, `icpx`, MKL, DPC++, `sycl-ls` |
| Level Zero loader (`level-zero`, `libze-dev`) | TBD | |
| Intel Level Zero GPU runtime (`intel-level-zero-gpu`) | TBD | Arrow Lake-U may need newer PPA |
| Intel OpenCL ICD (`intel-opencl-icd`) | TBD | |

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
| llama.cpp commit | TBD |
| Decode tok/s (median of 5) | TBD |
| Prompt | TBD |

## Build directory

Out-of-tree builds live under `~/.local/hypura-build/` to keep the source tree
clean.
