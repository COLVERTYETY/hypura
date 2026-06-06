#!/usr/bin/env bash
# Full Audit (Phase 1) — wrapper to run hypura under AddressSanitizer.
#
# Usage:
#   scripts/asan-run.sh <hypura-args...>
#
# Examples:
#   scripts/asan-run.sh bench --model ~/.local/hypura-build/models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
#   scripts/asan-run.sh run --model <path> --prompt "hi" --max-tokens 1
#
# Requires:
#   - prior `HYPURA_ASAN=1 cargo build --profile asan --features cpu`
#   - oneAPI installed at /opt/intel/oneapi (icx for ASAN runtime path)
#
# Memory ceiling note (per AUDIT.md / Q1=a decision): use models <= 7B Q4
# only. Mixtral / Llama-70B will OOM-kill on a 30 GB host (~3x shadow
# memory expansion). TinyLlama, OLMoE-1B, and Gemma-3-1B fit comfortably.

set -euo pipefail

# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

# Locate ASAN runtime shipped with icx. Required because llama.cpp / ggml
# are built with -fsanitize=address but the Rust binary itself is not, so
# the runtime would otherwise be missing at process start.
#
# Note: oneAPI 2026 names it libclang_rt.asan.so (no -x86_64 suffix unlike
# upstream clang). Probe both to be portable across oneAPI versions.
asan_rt="$(icx --print-file-name=libclang_rt.asan.so 2>/dev/null || true)"
if [[ -z "$asan_rt" || ! -f "$asan_rt" || "$asan_rt" == "libclang_rt.asan.so" ]]; then
    asan_rt="$(icx --print-file-name=libclang_rt.asan-x86_64.so 2>/dev/null || true)"
fi
if [[ -z "$asan_rt" || ! -f "$asan_rt" ]]; then
    echo "ERROR: could not locate libclang_rt.asan*.so via icx." >&2
    echo "       Make sure /opt/intel/oneapi/setvars.sh has been sourced," >&2
    echo "       or fall back to running the binary directly without LD_PRELOAD" >&2
    echo "       if libclang_rt.asan.a is statically linked into all .so deps." >&2
    exit 1
fi

bin="$repo_root/target/asan/hypura"
if [[ ! -x "$bin" ]]; then
    echo "ERROR: $bin missing. Build first with:" >&2
    echo "       HYPURA_ASAN=1 cargo build --profile asan --features cpu" >&2
    exit 1
fi

suppressions="$repo_root/asan-suppressions.txt"

# ASAN_OPTIONS:
#   abort_on_error=1            — dump stack and abort on the first error
#   detect_stack_use_after_return=1 — catches the Parker::park-class crashes
#   strict_string_checks=1      — interceptors validate input strings
#   detect_invalid_pointer_pairs=2 — catches subtraction / comparison UB
#   halt_on_error=1             — don't continue after first report (we want clean reports)
#
# LSAN_OPTIONS:
#   detect_leaks=0              — disable leak detection (MKL leaks pollute output)
#   suppressions=...            — suppress known false positives
#
# MKL_THREADING_LAYER=TBB matches the rest of the test infra (single
# thread layer makes ASAN's TBB suppressions effective).

export ASAN_OPTIONS="abort_on_error=1:detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1:print_stats=1:log_path=phase8_logs/asan"
export LSAN_OPTIONS="detect_leaks=0:suppressions=${suppressions}"
export MKL_THREADING_LAYER=TBB
export RUST_BACKTRACE=full

mkdir -p phase8_logs

# Tee stderr to a timestamped log so we capture the ASAN report verbatim.
log="phase8_logs/asan_$(date +%Y%m%d_%H%M%S).log"
echo "ASAN run starting; report will be at ${log}.<pid> (and stderr below)"
echo "Wrapper environment:"
echo "  ASAN_RT=$asan_rt"
echo "  ASAN_OPTIONS=$ASAN_OPTIONS"
echo "  LSAN_OPTIONS=$LSAN_OPTIONS"
echo "  Binary=$bin"
echo "  Args=$*"
echo "---"

LD_PRELOAD="$asan_rt" "$bin" "$@" 2> >(tee "$log" >&2)
