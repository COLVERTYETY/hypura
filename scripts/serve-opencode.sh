#!/usr/bin/env bash
# serve-opencode.sh — Start llama-server for opencode integration
#
# Uses the llama-server binary built from vendored llama.cpp.
# It handles chat templates, tool calling, and OpenAI API natively —
# no custom parsing code in Hypura required.
#
# Usage:
#   scripts/serve-opencode.sh [model_path]
#
# Default model: Gemma 4 26B-A4B (native <|tool_call> support)
# Fallback:      Gemma 3 4B (no native tool calling, but fast)
#
# Why not `hypura serve`?
#   hypura serve was built for NVMe expert-streaming, not general API serving.
#   llama-server reads Jinja templates from GGUF, handles tool calling for
#   capable models, and serves /v1/chat/completions natively.
#   For Mixtral/large-model NVMe streaming, use `hypura serve` instead.

set -euo pipefail

MODEL="${1:-$HOME/.local/hypura-build/models/gemma-4-26b-a4b-it-Q4_K_M.gguf}"
PORT="${PORT:-11435}"
CTX="${CTX:-8192}"

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

# Find the built llama-server binary
LLAMA_SRV=$(ls target/release/build/hypura-sys-*/out/build/bin/llama-server 2>/dev/null | head -1)
if [[ -z "$LLAMA_SRV" ]]; then
    echo "ERROR: llama-server not found. Build Hypura first (cargo build --release --features cpu)." >&2
    exit 1
fi

if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: model not found: $MODEL" >&2
    echo "Available models:" >&2
    ls ~/.local/hypura-build/models/*.gguf 2>/dev/null | while read f; do echo "  $f"; done
    exit 1
fi

source /opt/intel/oneapi/setvars.sh --force > /dev/null 2>&1 || true
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-TBB}"

echo "Starting llama-server:"
echo "  Binary:  $LLAMA_SRV"
echo "  Model:   $MODEL"
echo "  Port:    $PORT"
echo "  Context: $CTX tokens"
echo "  --jinja: chat template read from GGUF (tool calling for Gemma 4)"
echo ""
echo "opencode will connect via: http://127.0.0.1:$PORT/v1"
echo ""

exec "$LLAMA_SRV" \
    --model "$MODEL" \
    --port "$PORT" \
    --ctx-size "$CTX" \
    --jinja \
    --host 127.0.0.1 \
    "$@"
