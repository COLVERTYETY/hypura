#!/usr/bin/env bash
# Prefill-vs-decode sweep matrix (findings.md §15 / Phase C).
#
# Sweeps ctx × max_tokens for a single model, writing each cell to
# phase8_logs/matrix/<model>_ctx<N>_max<M>.json. Synthetic prompts
# of ~ctx/2 tokens leave KV-cache room for generation.
#
# Usage:
#   MODEL_TAG=olmoe MODEL=~/.local/hypura-build/models/OLMoE-1B-7B-...gguf \
#       scripts/sweep_prefill_decode.sh
#
# Optional overrides:
#   CTX_LIST="512 2048 4096 8192"
#   MAX_LIST="32 128 256 512"
#   BUDGET_GB=16

set -euo pipefail

source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true
export MKL_THREADING_LAYER=TBB

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

: "${MODEL:?set MODEL=/path/to/file.gguf}"
: "${MODEL_TAG:?set MODEL_TAG=<short-name-for-output-files>}"

ctx_list="${CTX_LIST:-512 2048 4096 8192}"
max_list="${MAX_LIST:-32 128 256 512}"
budget_gb="${BUDGET_GB:-16}"

export HYPURA_PLACEMENT_MODEL="${HYPURA_PLACEMENT_MODEL:-intel_uma}"
export HYPURA_MEMORY_BUDGET_GB="$budget_gb"
export RUST_LOG="${RUST_LOG:-warn}"

echo "=== prefill/decode sweep ==="
echo "model:     $MODEL"
echo "tag:       $MODEL_TAG"
echo "budget:    $budget_gb GB"
echo "ctx:       $ctx_list"
echo "max:       $max_list"
echo

for ctx in $ctx_list; do
    for maxtok in $max_list; do
        label="matrix/${MODEL_TAG}_ctx${ctx}_max${maxtok}"
        # Aim prompt at ~half of ctx to leave KV room for generation.
        prompt_tokens=$((ctx / 2))
        echo "--- ctx=$ctx max=$maxtok prompt~$prompt_tokens ---"
        HYPURA_PHASE8_LABEL="$label" \
            timeout 1200 ./target/release/hypura bench \
                --max-tokens "$maxtok" \
                --context "$ctx" \
                --prompt-tokens "$prompt_tokens" \
                "$MODEL" 2>&1 | grep -E "Generation|Wall|Pool:|throughput|prompt_tokens" | tail -4 || true
        echo
    done
done

echo "=== done; entries in phase8_logs/matrix/${MODEL_TAG}_* ==="
