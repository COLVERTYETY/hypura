# E4 Correctness Audit — multi-batch prefill expert loading

## Claim

Multi-batch prefill on Mixtral-style top-K MoE silently reads stale
expert weights for unrouted positions in the fused-tensor pool slot,
because [`intercept_router_output`](../../src/compute/nvme_backend/mod.rs)
stores only the LAST token's top-K in `selected_experts[L]`. The
post-router eval_callback then loads only those experts. The MoE
compute, however, gathers expert weights for the UNION of all
batch-token routings. Positions in the slot that were neither
predicted nor freshly loaded contain stale bytes from a previous
slot tenant (or zero pages if the slot was just released via
`MADV_FREE`).

## Mechanism trace

Per MoE layer L's forward pass, in graph topological order:

1. `ffn_inp-L` (or earlier non-expert tensor): `eval_callback(ask=true)`.
   `eval_callback_expert_streaming` reads `selected_experts[L]` —
   STALE from previous forward pass.
   `ensure_experts_loaded(L, stale_top_k)` runs. Pool slot rewrites.
   Cache reports any missing predicted experts → pread them.
2. Compute reaches `ffn_moe_argsort-L`. Router runs.
3. `ffn_moe_argsort-L` `eval_callback(ask=false)` →
   [`intercept_router_output`](../../src/compute/nvme_backend/mod.rs#L3392)
   reads the router output. For multi-token (`n_tokens > 1`) it
   explicitly takes ONLY the last token's row:

   ```rust
   let token_start = if n_tokens > 1 { n_tokens - 1 } else { 0 };
   for token in token_start..n_tokens {
       // ... captures only last token's top-K
   }
   ```

   So `selected_experts[L]` is now the last token's top-K (2 IDs for
   Mixtral), NOT the union across the batch.
4. Next post-router tensor (e.g. `ffn_moe_topk_weights-L`):
   `eval_callback(ask=true)`. Calls
   `ensure_experts_loaded(L, last_token_top_k)`. Loads 2 experts if
   not cached.
5. MoE dispatch tensors compute. They gather expert rows from the
   fused tensor at positions indexed by the per-token router output.
   The per-token routing collectively touches MORE positions than
   the last token's top-K. Positions for experts that no token in
   the batch routed to are not read. Positions for experts that
   SOME tokens routed to but the last token did not are read from
   STALE BYTES.

## Why output is empirically "model-like"

Batch 1 of any prefill is safe: `selected_experts` is initially empty,
so [the fallback at line 3187](../../src/compute/nvme_backend/mod.rs#L3187)
runs `ensure_experts_loaded(L, [0..7])` and loads ALL 8 experts of
every layer. Pool slots for layers 0..K (where K = pool capacity)
have all 8 experts populated. The CORRUPTION starts in batch 2 when
pool slots have been reassigned to a different layer and the
"load all" fallback no longer fires because `selected_experts` is
populated.

Even when corruption fires, the unrouted-but-required positions in
the slot are typically zero pages (after `release_layer` calls
`MADV_FREE` on the slot's backing memory and the kernel returns
demand-zero on next read). Quantized weight bytes interpreted as
zeros = zero expert contribution. The MoE dispatch then effectively
becomes "use only the experts that happened to be loaded; treat all
others as zero." Mixtral's residual paths preserve enough signal
that output is "model-like" but quality is degraded.

Sometimes positions contain stale Q4 quantized bytes from a previous
layer's expert. Those produce arbitrary but well-conditioned weight
contributions. Output gets weirder.

## Severity

- Correctness: SILENT, no abort or NaN. P0 in principle, P1 in
  practice given no user has complained.
- Performance: orthogonal — this bug does not directly slow runs.
- Test coverage: zero. No greedy-decode-output equivalence test
  against stock llama.cpp exists.

## Fix

In [`intercept_router_output`](../../src/compute/nvme_backend/mod.rs)
store the **union** of expert IDs across all batch tokens when
`n_tokens > 1`. The next `ask=true` eval_callback will then load
this union via `ensure_experts_loaded`, populating every slot
position the MoE dispatch will read.

Side-effect: the saved `selected_experts[L]` is now wider than the
last token's top-K. For NEXT forward pass (decode after prefill),
this triggers a wider pre-router predict-load. That is fine because:
- Decode is 1 token per batch → the pre-router predict-load is
  inherently speculative for that single token anyway. Loading the
  prefill batch's full union is harmless over-fetch.
- Once the first decode token's router fires, `selected_experts[L]`
  shrinks back to top-K for that single token.

This is a small change with a big correctness payoff.

## Stronger structural fix

E4.2 Mode 1 (`HYPURA_MOE_RESIDENT=on`) eliminates the entire bug
class: with all experts permanently resident, pool slot reassignment
no longer exists and the predict/post-router load dance disappears.
Once that lands, the union-fix becomes redundant. We still ship the
union-fix today because it is one-liner-sized and removes the
correctness hazard for users running without resident MoE.

## Verification plan

Once the fix is in place, add a test:

1. Run stock `llama-cli` with greedy decode on a fixed seed + prompt
   for Mixtral-8x7B Q4_K_M. Capture first 64 generated tokens.
2. Run `hypura run` with `--temperature 0` on the same prompt at
   `HYPURA_MEMORY_BUDGET_GB=16` (forces expert-streaming) AND at
   `HYPURA_MEMORY_BUDGET_GB=24` (full-resident control). Capture
   first 64 generated tokens.
3. Assert: all three outputs agree on the first ~10 tokens. Beyond
   ~10 tokens, floating-point reduction-order differences make exact
   token-equivalence unreliable on CPU MKL (see findings.md §6.7).
   Tier-equivalence (perplexity within stderr) is the rigorous
   check.

Skipped for the E4 sprint to keep momentum; tracked in the backlog.
