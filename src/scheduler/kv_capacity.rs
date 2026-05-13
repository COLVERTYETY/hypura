//! KV-cache capacity preflight (§15.7 follow-up).
//!
//! Phase C of the previous session caught a silent failure mode: when
//! `prompt_tokens + max_new_tokens > context_length`, `llama_decode`
//! errors out mid-loop, the bench harness misinterprets it as "fewer
//! tokens than max" (same shape as EOS), and the result-path never
//! runs — no JSON, no log, no Generation: line. User gets back
//! nothing.
//!
//! This module is the preflight that converts that silent failure
//! into a clean refusal at startup. Used by `hypura bench`
//! (hard-error with `--force` override) and `hypura inspect`
//! (warn-only audit when `--max-tokens` / `--prompt-tokens` are
//! supplied).

use thiserror::Error;

/// Inputs to a KV-capacity check. `reserve` covers BOS / special
/// tokens that llama.cpp injects beyond the user-visible prompt.
#[derive(Debug, Clone, Copy)]
pub struct KvCheck {
    pub context_length: u32,
    pub estimated_prompt_tokens: u32,
    pub max_new_tokens: u32,
    pub reserve: u32,
}

impl KvCheck {
    /// Helper: build with the default reserve (8 tokens).
    pub fn new(
        context_length: u32,
        estimated_prompt_tokens: u32,
        max_new_tokens: u32,
    ) -> Self {
        Self {
            context_length,
            estimated_prompt_tokens,
            max_new_tokens,
            reserve: 8,
        }
    }

    fn needed(&self) -> u32 {
        self.estimated_prompt_tokens
            .saturating_add(self.max_new_tokens)
            .saturating_add(self.reserve)
    }

    fn headroom(&self) -> i64 {
        self.context_length as i64 - self.needed() as i64
    }

    /// Hard validation. Returns `Insufficient` when KV cannot hold
    /// the requested prompt + generation. Used by bench preflight.
    pub fn validate(&self) -> Result<(), KvCapacityError> {
        let needed = self.needed();
        if needed <= self.context_length {
            return Ok(());
        }
        // Smallest ctx that would satisfy:
        let min_ctx = needed;
        // Largest max_new_tokens at this ctx:
        let max_safe_gen = self
            .context_length
            .saturating_sub(self.estimated_prompt_tokens)
            .saturating_sub(self.reserve);
        Err(KvCapacityError::Insufficient {
            prompt: self.estimated_prompt_tokens,
            max_new: self.max_new_tokens,
            reserve: self.reserve,
            needed,
            ctx: self.context_length,
            min_ctx,
            max_safe_gen,
        })
    }

    /// Soft audit returning a `KvAuditReport` with a level + message.
    /// Used by `hypura inspect` to print non-blocking warnings.
    pub fn audit(&self) -> KvAuditReport {
        let headroom = self.headroom();
        let needed = self.needed();
        let ten_percent = (self.context_length as i64) / 10;
        let level = if headroom < 0 {
            KvAuditLevel::Insufficient
        } else if headroom < ten_percent {
            KvAuditLevel::Tight
        } else {
            KvAuditLevel::Ok
        };
        let message = match level {
            KvAuditLevel::Ok => format!(
                "ok — {headroom} tokens headroom out of {} ({:.0}%)",
                self.context_length,
                100.0 * headroom as f64 / self.context_length.max(1) as f64,
            ),
            KvAuditLevel::Tight => format!(
                "tight — only {headroom} tokens headroom (< 10% of ctx={})",
                self.context_length,
            ),
            KvAuditLevel::Insufficient => format!(
                "infeasible — needed {needed} > ctx={}; min_ctx={} or max_gen<={}",
                self.context_length,
                needed,
                self.context_length
                    .saturating_sub(self.estimated_prompt_tokens)
                    .saturating_sub(self.reserve),
            ),
        };
        KvAuditReport {
            level,
            headroom,
            needed,
            message,
        }
    }
}

/// Error returned by `KvCheck::validate`. The Display impl is the
/// user-facing message that the bench preflight prints with
/// remediation hints.
#[derive(Debug, Error)]
pub enum KvCapacityError {
    #[error(
        "KV capacity insufficient: prompt ({prompt}) + max_new ({max_new}) + reserve ({reserve}) \
         = {needed} > context ({ctx}). Increase --context to >= {min_ctx} \
         or reduce --max-tokens to <= {max_safe_gen}."
    )]
    Insufficient {
        prompt: u32,
        max_new: u32,
        reserve: u32,
        needed: u32,
        ctx: u32,
        min_ctx: u32,
        max_safe_gen: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvAuditLevel {
    Ok,
    Tight,
    Insufficient,
}

#[derive(Debug, Clone)]
pub struct KvAuditReport {
    pub level: KvAuditLevel,
    /// Signed headroom in tokens (negative = infeasible).
    pub headroom: i64,
    pub needed: u32,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_ok_when_headroom_positive() {
        let c = KvCheck::new(2048, 256, 128);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn validate_errors_with_min_ctx_and_max_safe_gen_in_message() {
        let c = KvCheck::new(512, 256, 512); // the empirical failing case
        let err = c.validate().unwrap_err();
        let msg = format!("{err}");
        // The user-facing message includes the required minimum ctx
        // (776 = 256 + 512 + 8) and the largest safe generation
        // (248 = 512 - 256 - 8) so the user can fix in either direction.
        assert!(msg.contains("776"), "missing min_ctx (776): {msg}");
        assert!(msg.contains("248"), "missing max_safe_gen (248): {msg}");
        assert!(
            msg.contains(">= 776"),
            "expected '>= 776' phrasing: {msg}",
        );
        assert!(
            msg.contains("<= 248"),
            "expected '<= 248' phrasing: {msg}",
        );
    }

    #[test]
    fn audit_returns_tight_at_below_10pct_headroom() {
        // ctx=1000, needed=950, headroom=50, 10% threshold=100 → Tight.
        let c = KvCheck {
            context_length: 1000,
            estimated_prompt_tokens: 900,
            max_new_tokens: 42,
            reserve: 8,
        };
        let report = c.audit();
        assert_eq!(report.level, KvAuditLevel::Tight);
        assert_eq!(report.headroom, 50);
    }

    #[test]
    fn audit_returns_insufficient_when_negative() {
        let c = KvCheck::new(512, 256, 512);
        let r = c.audit();
        assert_eq!(r.level, KvAuditLevel::Insufficient);
        assert!(r.headroom < 0);
        assert!(r.message.contains("infeasible"));
    }

    #[test]
    fn audit_returns_ok_when_plenty_of_headroom() {
        let c = KvCheck::new(8192, 256, 128);
        assert_eq!(c.audit().level, KvAuditLevel::Ok);
    }

    #[test]
    fn error_message_includes_actionable_remedies() {
        let err = KvCheck::new(512, 256, 512).validate().unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("Increase --context"));
        assert!(msg.contains("reduce --max-tokens"));
    }

    #[test]
    fn saturating_arithmetic_handles_extreme_inputs() {
        // Sanity: u32 overflow shouldn't panic.
        let c = KvCheck {
            context_length: 100,
            estimated_prompt_tokens: u32::MAX - 10,
            max_new_tokens: 20,
            reserve: 8,
        };
        let _ = c.validate(); // should not panic
        let _ = c.audit();
    }
}
