#!/usr/bin/env bash
# bench-opencode.sh — end-to-end latency benchmark for Hypura + opencode
#
# Measures the five scenario matrix that reflects real opencode workload:
#   S0 warmup           — discard; exercises cold code paths
#   S1 cold_short       — short coding prompt, measures cold-start TTFT
#   S2 cold_2k          — ~2K-token code-review prompt, measures prefill cost
#   S3 warm_continuation — same prompt as S2, measures KV-reuse benefit
#   S4 multi_turn       — S2 prompt + S2 response + follow-up question
#
# Two measurement layers:
#   Layer 1  — direct Ollama API via curl  (Hypura server in isolation)
#   Layer 2  — opencode run --format json  (full opencode stack; opt-in)
#
# Usage:
#   HYPURA_MODEL_PATH=/path/to/model.gguf scripts/bench-opencode.sh
#
# Optional env knobs:
#   HYPURA_SERVER       base URL (default http://127.0.0.1:11435)
#   MODEL               Ollama model ID served  (default Models = Granite 1B)
#   BENCH_OUTDIR        output directory (default phase8_logs/opencode_bench/<ts>)
#   SKIP_SERVE          1 = assume server already running; 0 = start it (default 0)
#   HYPURA_BIN          path to hypura binary   (default ./target/release/hypura)
#   MAX_TOKENS          tokens to generate per scenario (default 64)
#   RUN_OPENCODE_LAYER  1 = also run Layer 2 via opencode CLI (default 0)
#   HYPURA_KV_REUSE     on/off — passed to hypura serve (default on)
#   CONTEXT             context window for hypura serve  (default 8192)
#
# Output:
#   $BENCH_OUTDIR/results.jsonl   — one JSON record per scenario
#   $BENCH_OUTDIR/SUMMARY.md      — markdown table summary
#   $BENCH_OUTDIR/serve.log       — hypura serve output (when started here)
#   $BENCH_OUTDIR/opencode_*.jsonl — raw opencode event streams (Layer 2 only)
#
# Dependencies: bash >=4, curl, jq

set -euo pipefail

# ─── Configuration ────────────────────────────────────────────────────────────

HYPURA_SERVER="${HYPURA_SERVER:-http://127.0.0.1:11435}"
MODEL="${MODEL:-Models}"
MAX_TOKENS="${MAX_TOKENS:-64}"
SKIP_SERVE="${SKIP_SERVE:-0}"
HYPURA_BIN="${HYPURA_BIN:-./target/release/hypura}"
RUN_OPENCODE_LAYER="${RUN_OPENCODE_LAYER:-0}"
CONTEXT="${CONTEXT:-8192}"
export HYPURA_KV_REUSE="${HYPURA_KV_REUSE:-on}"

ts_label="$(date +%Y%m%d_%H%M%S)"
BENCH_OUTDIR="${BENCH_OUTDIR:-phase8_logs/opencode_bench/${ts_label}}"

# ─── Dependency checks ────────────────────────────────────────────────────────

for dep in jq curl; do
    if ! command -v "$dep" &>/dev/null; then
        echo "ERROR: $dep is required. Install: sudo apt install $dep" >&2
        exit 1
    fi
done

# ─── Setup ────────────────────────────────────────────────────────────────────

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

mkdir -p "$BENCH_OUTDIR"
RESULTS_JSONL="$BENCH_OUTDIR/results.jsonl"
SUMMARY="$BENCH_OUTDIR/SUMMARY.md"
SERVE_LOG="$BENCH_OUTDIR/serve.log"
SERVE_PID=""

# Source oneAPI environment if it is not already initialized.
# setvars.sh must be sourced before this script when the server is started
# without SKIP_SERVE=1, because sourcing it inside a set -euo pipefail
# script can unexpectedly exit the parent shell.
# If ONEAPI_ROOT is not set and the script is running without a pre-sourced
# env, emit a warning but continue (server may fail to start in that case).
if [[ -z "${ONEAPI_ROOT:-}" && -f /opt/intel/oneapi/setvars.sh ]]; then
    echo "NOTE: oneAPI env not initialized. Run: source /opt/intel/oneapi/setvars.sh" >&2
    echo "      Continuing — bench Layer 1 (curl) works without it." >&2
fi
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-TBB}"

# ─── Prompt corpus ────────────────────────────────────────────────────────────

# S1 short coding prompt (~120 tokens)
PROMPT_SHORT="Write a Rust function named sum_of_even_squares that takes \
a slice of i32 values and returns the sum of the squares of all even elements. \
Include doc-comments and a short example."

# S2 long code-review prompt (~2 K tokens)
# Mirrors the real opencode pattern: system prompt + code context + question.
read -r -d '' PROMPT_2K << 'PROMPT_EOF' || true
You are a senior Rust systems engineer reviewing code for a storage-tier-aware
LLM inference scheduler called Hypura.  Hypura streams large language model
expert tensors from NVMe into RAM on demand during inference, so that models
larger than available memory can run on consumer laptops.

The following function is the core pool-slot eviction logic.  Each "slot" is a
323 MB aligned buffer region that holds one layer's worth of fused MoE expert
tensors for Mixtral 8x7B.  The pool has 18 slots and must serve 32 layers,
so the eviction policy matters for cache hit rate and decode throughput.

```rust
pub fn allocate_layer_with_hint(
    &mut self,
    layer_idx: u32,
    num_tensors: usize,
    current_layer: u32,
    prev_active_layer: i32,
    keep_hint: &[u32],
) -> (Vec<usize>, Vec<u32>) {
    // Fast path: already allocated.
    if let Some(existing) = self.layer_slots.get(&layer_idx) {
        return (existing.iter().map(|&s| s * self.slot_size).collect(), Vec::new());
    }
    let mut slots   = Vec::with_capacity(num_tensors);
    let mut evicted = Vec::new();

    for _ in 0..num_tensors {
        if let Some(slot) = self.free_slots.pop() {
            slots.push(slot);
        } else {
            // Pool full: pick a victim.
            let evictable: Vec<u32> = self.layer_slots.keys()
                .copied()
                .filter(|&l| {
                    l != layer_idx
                        && l != current_layer
                        && (prev_active_layer < 0 || l != prev_active_layer as u32)
                })
                .collect();

            let (cold, warm): (Vec<u32>, Vec<u32>) =
                evictable.iter().copied().partition(|l| !keep_hint.contains(l));
            let pick_from = if !cold.is_empty() { &cold } else { &warm };

            let victim = pick_from.iter().copied().min().unwrap_or_else(|| {
                self.layer_slots.keys()
                    .filter(|&&l| l != layer_idx)
                    .copied()
                    .min()
                    .unwrap_or(0)
            });

            // Drain ALL in-flight I/O before evicting.
            self.drain_io();   // <-- global barrier; blocks entire inference thread
            self.evictions.fetch_add(1, Ordering::Relaxed);
            self.release_layer(victim);
            if !evicted.contains(&victim) {
                evicted.push(victim);
            }
            let slot = self.free_slots.pop().expect("pool exhausted after eviction");
            slots.push(slot);
        }
    }
    self.admissions.fetch_add(num_tensors as u64, Ordering::Relaxed);
    self.layer_slots.insert(layer_idx, slots.clone());
    (slots.iter().map(|&s| s * self.slot_size).collect(), evicted)
}
```

Observed behaviour on a Lenovo laptop (Arrow Lake-U, 30 GB LPDDR5X, 1 TB NVMe):
- Mixtral 8x7B Q4_K_M at 16 GB budget: 1.6 tok/s decode.
- A process snapshot shows 60% CPU trough during inference — the main thread
  is idle for ~400 ms per decode token, correlating exactly with drain_io calls.
- Stock llama.cpp on the same hardware reaches 5.07 tok/s decode (3.2x faster).

Please provide:
1. A correctness analysis of the eviction and slot-reassignment logic.
2. An explanation of why drain_io() causes a 400 ms stall per token on this hardware.
3. A concrete proposal for per-slot generation counters that would eliminate the
   global barrier (the "audit R2" item referenced in the codebase).
4. Any other performance or safety issues you notice.
PROMPT_EOF

# S4 follow-up question (appended to S2 context after the model's response)
FOLLOWUP_Q="Given the per-slot generation counter design you described, \
what is the minimal change to the IoPoolTask struct to carry the slot generation, \
and how does the drain path use it to wait only on the one slot being evicted?"

# ─── Server management ────────────────────────────────────────────────────────

start_serve() {
    local model_path="${HYPURA_MODEL_PATH:?set HYPURA_MODEL_PATH=/path/to/model.gguf}"
    local port
    port="${HYPURA_SERVER##*:}"
    echo "Starting hypura serve on port $port (context=$CONTEXT, kv_reuse=$HYPURA_KV_REUSE) ..."
    HYPURA_KV_REUSE="$HYPURA_KV_REUSE" \
        "$HYPURA_BIN" serve \
            --port "$port" \
            --context "$CONTEXT" \
            "$model_path" \
            >"$SERVE_LOG" 2>&1 &
    SERVE_PID=$!

    local deadline=$(( $(date +%s) + 180 ))
    echo -n "Waiting for server"
    while [[ $(date +%s) -lt $deadline ]]; do
        if curl -sf "$HYPURA_SERVER/" >/dev/null 2>&1; then
            echo " ready (PID=$SERVE_PID)"
            return 0
        fi
        if ! kill -0 "$SERVE_PID" 2>/dev/null; then
            echo ""
            echo "ERROR: hypura serve exited. Last 20 lines of $SERVE_LOG:" >&2
            tail -20 "$SERVE_LOG" >&2
            exit 1
        fi
        echo -n "."
        sleep 2
    done
    echo ""
    echo "ERROR: server not ready within 180 s" >&2
    tail -20 "$SERVE_LOG" >&2
    exit 1
}

stop_serve() {
    if [[ -n "$SERVE_PID" ]] && kill -0 "$SERVE_PID" 2>/dev/null; then
        echo ""
        echo "Stopping hypura serve (PID=$SERVE_PID) ..."
        kill "$SERVE_PID" 2>/dev/null || true
        wait "$SERVE_PID" 2>/dev/null || true
    fi
}
trap stop_serve EXIT

# ─── Measurement helpers ──────────────────────────────────────────────────────

# run_generate SCENARIO PROMPT MAX_TOKENS
# POST /api/generate, measure TTFT via first-byte timing, extract Ollama metrics.
# Appends one JSON record to $RESULTS_JSONL.
run_generate() {
    local scenario="$1"
    local prompt="$2"
    local max_tokens="${3:-$MAX_TOKENS}"
    local tmp
    tmp=$(mktemp /tmp/hbench_XXXXXX.ndjson)

    echo "--- $scenario ---"

    local payload
    payload=$(jq -n \
        --arg  model      "$MODEL" \
        --arg  prompt     "$prompt" \
        --argjson max_tok "$max_tokens" \
        '{model:$model, prompt:$prompt, stream:true,
          options:{num_predict:$max_tok}}')

    local t_start_ns
    t_start_ns=$(date +%s%N)

    # Stream response; timestamp first non-empty line as TTFT indicator.
    local t_first_ns=0 line_count=0
    while IFS= read -r line; do
        if [[ $line_count -eq 0 && -n "$line" ]]; then
            t_first_ns=$(date +%s%N)
        fi
        printf '%s\n' "$line" >>"$tmp"
        line_count=$(( line_count + 1 ))
    done < <(curl -s --no-buffer \
        -X POST "$HYPURA_SERVER/api/generate" \
        -H 'Content-Type: application/json' \
        -d "$payload" 2>/dev/null)

    # Metrics
    local ttft_ms=0
    if [[ $t_first_ns -gt 0 ]]; then
        ttft_ms=$(awk "BEGIN{printf \"%.1f\", ($t_first_ns - $t_start_ns)/1e6}")
    fi

    local done_line
    done_line=$(grep '"done":true' "$tmp" 2>/dev/null | tail -1 || true)
    rm -f "$tmp"

    local prompt_tokens=0 eval_tokens=0
    local prefill_tok_s=0 decode_tok_s=0 total_wall_s=0

    if [[ -n "$done_line" ]]; then
        prompt_tokens=$(printf '%s' "$done_line" | jq -r '.prompt_eval_count // 0')
        eval_tokens=$(printf '%s'   "$done_line" | jq -r '.eval_count // 0')
        local peval_ns decode_ns total_ns
        peval_ns=$(printf '%s'  "$done_line" | jq -r '.prompt_eval_duration // 0')
        decode_ns=$(printf '%s' "$done_line" | jq -r '.eval_duration // 0')
        total_ns=$(printf '%s'  "$done_line" | jq -r '.total_duration // 0')
        prefill_tok_s=$(awk "BEGIN{if($peval_ns>0) printf \"%.2f\", $prompt_tokens/($peval_ns/1e9); else print 0}")
        decode_tok_s=$(awk  "BEGIN{if($decode_ns>0) printf \"%.2f\", $eval_tokens/($decode_ns/1e9); else print 0}")
        total_wall_s=$(awk  "BEGIN{printf \"%.2f\", $total_ns/1e9}")
    fi

    printf "  TTFT %s ms  |  prefill %s tok/s  |  decode %s tok/s  |  wall %s s  |  prompt %s tok  |  gen %s tok\n" \
        "$ttft_ms" "$prefill_tok_s" "$decode_tok_s" "$total_wall_s" \
        "$prompt_tokens" "$eval_tokens"

    jq -n \
        --arg  scenario     "$scenario" \
        --arg  model        "$MODEL" \
        --argjson ttft_ms         "$ttft_ms" \
        --argjson prefill_tok_s   "$prefill_tok_s" \
        --argjson decode_tok_s    "$decode_tok_s" \
        --argjson total_wall_s    "$total_wall_s" \
        --argjson prompt_tokens   "$prompt_tokens" \
        --argjson eval_tokens     "$eval_tokens" \
        --arg  kv_reuse     "$HYPURA_KV_REUSE" \
        --arg  ts           "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        '{scenario:$scenario, model:$model, layer:"api",
          ttft_ms:$ttft_ms, prefill_tok_s:$prefill_tok_s,
          decode_tok_s:$decode_tok_s, total_wall_s:$total_wall_s,
          prompt_tokens:$prompt_tokens, eval_tokens:$eval_tokens,
          kv_reuse:$kv_reuse, ts:$ts}' \
        >>"$RESULTS_JSONL"
}

# run_opencode_scenario SCENARIO MESSAGE
# Uses opencode run --format json to measure e2e TTFT through the full stack.
# Only runs when RUN_OPENCODE_LAYER=1 and opencode is in PATH.
run_opencode_scenario() {
    local scenario="$1"
    local message="$2"
    if [[ "$RUN_OPENCODE_LAYER" != "1" ]]; then
        return
    fi
    local ocbin
    ocbin=$(command -v opencode 2>/dev/null || true)
    if [[ -z "$ocbin" ]]; then
        echo "  [opencode layer] SKIP: opencode not in PATH"
        return
    fi

    local out_file="$BENCH_OUTDIR/opencode_${scenario}.jsonl"
    echo "--- ${scenario} (opencode layer) ---"

    local t_start_ns
    t_start_ns=$(date +%s%N)
    local t_first_ns=0 first_seen=0

    while IFS= read -r ev; do
        printf '%s\n' "$ev" >>"$out_file"
        if [[ $first_seen -eq 0 ]]; then
            # opencode --format json emits AI SDK streaming protocol events.
            # First content delta carries type "text-delta".
            if printf '%s' "$ev" | jq -e '.type == "text-delta"' >/dev/null 2>&1; then
                t_first_ns=$(date +%s%N)
                first_seen=1
            fi
        fi
    done < <("$ocbin" run \
        --format json \
        --model "ollama/$MODEL" \
        "$message" 2>/dev/null || true)

    local t_end_ns
    t_end_ns=$(date +%s%N)

    local e2e_ttft_ms=0
    if [[ $t_first_ns -gt 0 ]]; then
        e2e_ttft_ms=$(awk "BEGIN{printf \"%.1f\", ($t_first_ns - $t_start_ns)/1e6}")
    fi
    local e2e_wall_s
    e2e_wall_s=$(awk "BEGIN{printf \"%.2f\", ($t_end_ns - $t_start_ns)/1e9}")

    printf "  e2e TTFT %s ms  |  e2e wall %s s\n" "$e2e_ttft_ms" "$e2e_wall_s"

    jq -n \
        --arg  scenario       "${scenario}_oc" \
        --arg  model          "$MODEL" \
        --argjson e2e_ttft_ms "$e2e_ttft_ms" \
        --argjson e2e_wall_s  "$e2e_wall_s" \
        --arg  kv_reuse       "$HYPURA_KV_REUSE" \
        --arg  ts             "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        '{scenario:$scenario, model:$model, layer:"opencode",
          e2e_ttft_ms:$e2e_ttft_ms, e2e_wall_s:$e2e_wall_s,
          kv_reuse:$kv_reuse, ts:$ts}' \
        >>"$RESULTS_JSONL"
}

# ─── Summary generator ────────────────────────────────────────────────────────

write_summary() {
    local kv_reuse_pct=""
    local s2_ttft s3_ttft s2_decode s3_decode
    s2_ttft=$(jq -r 'select(.scenario=="cold_2k") | .ttft_ms' "$RESULTS_JSONL" 2>/dev/null | tail -1 || echo "n/a")
    s3_ttft=$(jq -r 'select(.scenario=="warm_continuation") | .ttft_ms' "$RESULTS_JSONL" 2>/dev/null | tail -1 || echo "n/a")
    s2_decode=$(jq -r 'select(.scenario=="cold_2k") | .decode_tok_s' "$RESULTS_JSONL" 2>/dev/null | tail -1 || echo "n/a")
    s3_decode=$(jq -r 'select(.scenario=="warm_continuation") | .decode_tok_s' "$RESULTS_JSONL" 2>/dev/null | tail -1 || echo "n/a")

    if [[ "$s2_ttft" != "n/a" && "$s3_ttft" != "n/a" ]] && \
       [[ "$s2_ttft" != "0" && "$s2_ttft" != "0.0" ]]; then
        kv_reuse_pct=$(awk "BEGIN{printf \"%.0f\", (1 - $s3_ttft / $s2_ttft) * 100}" 2>/dev/null || echo "n/a")
    fi

    cat >"$SUMMARY" <<EOF
# Hypura × opencode Benchmark — ${ts_label}

**Model:** \`${MODEL}\`  
**Context:** ${CONTEXT} tokens  
**KV reuse:** \`HYPURA_KV_REUSE=${HYPURA_KV_REUSE}\`

## Results (Layer 1: Direct Ollama API)

| Scenario | TTFT ms | Prefill tok/s | Decode tok/s | Wall s | Prompt tok | Gen tok |
|----------|--------:|--------------:|-------------:|-------:|-----------:|--------:|
$(jq -r 'select(.layer=="api") |
  "| \(.scenario) | \(.ttft_ms) | \(.prefill_tok_s) | \(.decode_tok_s) | \(.total_wall_s) | \(.prompt_tokens) | \(.eval_tokens) |"' \
  "$RESULTS_JSONL" 2>/dev/null || echo "| (no data) | | | | | | |")

## KV Reuse Summary

- **Cold 2K TTFT:** ${s2_ttft} ms
- **Warm continuation TTFT:** ${s3_ttft} ms  
- **TTFT reduction (KV reuse):** ${kv_reuse_pct}%

A warm continuation should have TTFT ≈ first-decode-step latency (no prefill).  
If warm_continuation TTFT ≈ cold_2k TTFT, KV reuse is not active or the prompts differ.

## Interpretation

| Metric | Good | Needs work |
|--------|------|-----------|
| Cold 2K TTFT | < 5 s (small model) / < 120 s (Mixtral) | > 300 s |
| Decode tok/s | > 5 (small) / > 1 (Mixtral streaming) | < 0.5 |
| KV reuse TTFT reduction | > 80% on warm turn | < 20% |

## Raw data

See \`results.jsonl\` for full JSON records.  
Serve log: \`serve.log\` (if started by this script).
EOF

    echo ""
    echo "=============================="
    echo " Summary written to: $SUMMARY"
    echo "=============================="
    echo ""
    cat "$SUMMARY"
}

# ─── Main ─────────────────────────────────────────────────────────────────────

echo "======================================================="
echo " Hypura x opencode benchmark   $(date)"
echo "======================================================="
echo " Server:        $HYPURA_SERVER"
echo " Model:         $MODEL"
echo " Context:       $CONTEXT tokens"
echo " Max gen:       $MAX_TOKENS tokens"
echo " KV reuse:      $HYPURA_KV_REUSE"
echo " opencode layer: $RUN_OPENCODE_LAYER"
echo " Output dir:    $BENCH_OUTDIR"
echo "======================================================="
echo ""

if [[ "$SKIP_SERVE" != "1" ]]; then
    start_serve
fi

if ! curl -sf "$HYPURA_SERVER/" >/dev/null 2>&1; then
    echo "ERROR: server at $HYPURA_SERVER is not responding." >&2
    echo "  Start with: HYPURA_MODEL_PATH=/path/to/model.gguf scripts/bench-opencode.sh" >&2
    echo "  Or point at a running instance: SKIP_SERVE=1 HYPURA_SERVER=http://... $0" >&2
    exit 1
fi

: >"$RESULTS_JSONL"

echo "Running scenario matrix ..."
echo ""

# S0 — warmup (discarded; not written to results)
echo "--- S0 warmup (discarded) ---"
curl -s \
    -X POST "$HYPURA_SERVER/api/generate" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"hello\",\"stream\":false,\"options\":{\"num_predict\":4}}" \
    >/dev/null 2>&1 || true
echo "  done"
echo ""

# S1 — cold short coding prompt
run_generate "cold_short" "$PROMPT_SHORT" "$MAX_TOKENS"
run_opencode_scenario "cold_short" "$PROMPT_SHORT"
echo ""

# S2 — cold 2K code review
run_generate "cold_2k" "$PROMPT_2K" 128
run_opencode_scenario "cold_2k" "$PROMPT_2K"
echo ""

# Collect S2 response text to build the S4 multi-turn prompt.
# Use a short non-streaming call to get response text.
S2_RESPONSE=$(curl -s \
    -X POST "$HYPURA_SERVER/api/generate" \
    -H 'Content-Type: application/json' \
    -d "$(jq -n \
        --arg model "$MODEL" \
        --arg prompt "$PROMPT_2K" \
        '{model:$model, prompt:$prompt, stream:false,
          options:{num_predict:80}}')" 2>/dev/null \
    | jq -r '.response // ""' \
    | head -c 600 || echo "(no response)")

# S3 — warm continuation: identical prompt to S2 → KV cache should fire
echo "  [S3 uses the same prompt as S2 to test KV reuse — check kv_skipped in serve log]"
run_generate "warm_continuation" "$PROMPT_2K" "$MAX_TOKENS"
run_opencode_scenario "warm_continuation" "$PROMPT_2K"
echo ""

# S4 — multi-turn: S2 prompt + S2 response + follow-up question
PROMPT_MULTI="${PROMPT_2K}

--- Assistant ---
${S2_RESPONSE}

--- User ---
${FOLLOWUP_Q}"

run_generate "multi_turn" "$PROMPT_MULTI" "$MAX_TOKENS"
run_opencode_scenario "multi_turn" "$FOLLOWUP_Q"
echo ""

# ─── Summary ──────────────────────────────────────────────────────────────────
write_summary

echo "Raw results: $RESULTS_JSONL"
echo ""
echo "To compare KV reuse on/off:"
echo "  HYPURA_KV_REUSE=off SKIP_SERVE=1 $0"
echo ""
