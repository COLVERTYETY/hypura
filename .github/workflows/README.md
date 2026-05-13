# CI

`ci.yml` runs on every push/PR to `main` and `intel-port`:

| Job | Runner | Blocking? | What it checks |
|---|---|---|---|
| `lint` | ubuntu-24.04 | yes | `cargo fmt --check` + `cargo clippy --features cpu -- -D warnings` |
| `build-cpu` | ubuntu-24.04 | yes | Installs Intel MKL, builds + tests `--features cpu` |
| `build-sycl` | ubuntu-24.04 | `continue-on-error: true` (placeholder) | See SYCL note below |
| `macos-smoke` | macos-14 | yes | `cargo check` with default features (Metal path) |

## SYCL CI

GitHub-hosted runners don't ship Intel iGPU + Level Zero, and a full
oneAPI DPC++ install takes ~10 minutes of wall time. The pragmatic path
is a self-hosted runner with `intel-basekit` pre-installed and a real
Arc/Xe device exposed (`--device /dev/dri`):

1. Provision a Linux box with oneAPI 2025.3 + Level Zero.
2. Register it with `runs-on: [self-hosted, sycl]`.
3. Replace the `build-sycl` job body with a real build:
   ```yaml
   runs-on: [self-hosted, sycl]
   continue-on-error: false
   steps:
     - uses: actions/checkout@v4
       with:
         submodules: recursive
     - name: cargo build (sycl)
       run: |
         source /opt/intel/oneapi/setvars.sh
         export MKL_THREADING_LAYER=TBB
         cargo build --release --no-default-features --features sycl
   ```

Until then the job exists so the matrix is visible but doesn't gate merges.

## Why these gates

- **`lint`**: catches formatting + obvious clippy regressions across
  the dual-backend cfg gates before they reach build.
- **`build-cpu`**: the production-safe backend per `findings.md` §5.2.
  Must always be green.
- **`build-sycl`**: known-fragile (3 upstream kernel bugs documented),
  so it's allowed to fail loudly without blocking.
- **`macos-smoke`**: protects the Metal path the project was originally
  built for; smoke-only because we don't currently maintain a real Mac
  test runner.
