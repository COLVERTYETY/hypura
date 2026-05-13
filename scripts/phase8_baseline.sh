#!/usr/bin/env bash
# P2-D2-baseline / P4-D4-matrix driver.
#
# Runs `hypura bench` with the Phase 8 reference workloads and writes
# the streaming counter snapshots to phase8_logs/<label>.json via the
# HYPURA_PHASE8_LABEL env knob added in P2-C1.
#
# This is the trigger-and-go script the next session uses to capture
# the empirical baseline that D2/D3/D4/F2 hangs on. Each run takes
# minutes to hours depending on model + memory budget; nothing here
# can be done in-chat.
#
# Usage:
#   scripts/phase8_baseline.sh <mixtral|gemma4|llama70> [extra-bench-args...]
#
# Required env (must point at real GGUF files, large):
#   HYPURA_MODEL_MIXTRAL    e.g. ~/test-models/mixtral-8x7b-instruct.Q3_K_M.gguf
#   HYPURA_MODEL_GEMMA4     e.g. ~/test-models/gemma-2-27b-it-Q4_K_M.gguf
#   HYPURA_MODEL_LLAMA70    e.g. ~/test-models/llama-3.3-70b-instruct.Q4_K_M.gguf
#
# Output: phase8_logs/<label>_<timestamp>.json containing the full
# BenchmarkResult including the StreamingSummary block needed for
# D2/D3 diagnosis.

set -euo pipefail

# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true
export MKL_THREADING_LAYER=TBB

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

model_key="${1:-}"
shift || true

case "$model_key" in
    mixtral)
        model="${HYPURA_MODEL_MIXTRAL:?set HYPURA_MODEL_MIXTRAL to a Mixtral-8x7B-Q3 path}"
        label="mixtral_q3_phase2_baseline"
        # Per findings.md §12: cap memory to force ExpertStreaming on
        # the 32 GB dev box.
        export HYPURA_MEMORY_BUDGET_GB=16
        export HYPURA_IOPOOL_WORKERS=2
        ;;
    gemma4)
        model="${HYPURA_MODEL_GEMMA4:?set HYPURA_MODEL_GEMMA4 to a Gemma-2-27B path}"
        label="gemma4_q4_phase2_baseline"
        export HYPURA_MEMORY_BUDGET_GB=16
        export HYPURA_IOPOOL_WORKERS=2
        ;;
    llama70)
        model="${HYPURA_MODEL_LLAMA70:?set HYPURA_MODEL_LLAMA70 to a Llama-3.3-70B-Q4 path}"
        label="llama70_q4_phase2_baseline"
        export HYPURA_MEMORY_BUDGET_GB=16
        export HYPURA_IOPOOL_WORKERS=2
        ;;
    *)
        echo "Usage: $0 <mixtral|gemma4|llama70> [extra bench args]" >&2
        exit 2
        ;;
esac

ts="$(date +%Y%m%d-%H%M%S)"
export HYPURA_PHASE8_LABEL="${label}_${ts}"
export RUST_LOG="${RUST_LOG:-info}"

echo "=== Phase 8 baseline: $model_key ==="
echo "Model:  $model"
echo "Label:  $HYPURA_PHASE8_LABEL"
echo "Output: phase8_logs/$HYPURA_PHASE8_LABEL.json"
echo "Env:    HYPURA_MEMORY_BUDGET_GB=$HYPURA_MEMORY_BUDGET_GB HYPURA_IOPOOL_WORKERS=$HYPURA_IOPOOL_WORKERS"
echo

cargo run --release --no-default-features --features cpu -- \
    bench --max-tokens 64 --context 2048 "$@" "$model"
