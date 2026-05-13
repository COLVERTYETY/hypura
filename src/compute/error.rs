//! Typed errors for the `compute` module boundary.
//!
//! Scaffolding for the panic-debt paydown work (review item B). Today the
//! compute hot path returns `anyhow::Error` and panics via 150-odd
//! `.unwrap()` calls. The migration plan is:
//!
//! 1. Introduce typed errors per subsystem (this file).
//! 2. Convert hot-path call sites in `nvme_backend.rs`, `inference.rs`,
//!    and `prefetch_driver.rs` to return these instead of unwrapping.
//! 3. Bubble through to `anyhow::Error` at the CLI boundary via the
//!    `?`-based `From` impls below.
//!
//! No call sites consume these yet — landing the types first means the
//! per-file panic-cleanup PRs (B3) can land as small mechanical patches.

use std::path::PathBuf;

use thiserror::Error;

/// Errors originating from the NVMe-tier I/O pool and custom buffer type.
#[derive(Debug, Error)]
pub enum NvmeBackendError {
    #[error("io error on {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("alignment violation: required {required} bytes, got buffer aligned to {got}")]
    Alignment { required: usize, got: usize },

    #[error("worker pool has been shut down")]
    WorkerPoolShutdown,

    #[error("tensor {name:?} not found in placement plan")]
    TensorNotInPlan { name: String },

    #[error("region split produced 0 chunks for {bytes}-byte read across {workers} workers")]
    EmptyRegionSplit { bytes: u64, workers: usize },

    #[error("ggml buffer-type FFI returned null for {what}")]
    GgmlNullPointer { what: &'static str },
}

/// Errors originating from the inference engine.
#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("model load failed: {0}")]
    LoadFailed(String),

    #[error("llama backend returned {code} from {operation}")]
    BackendError { operation: &'static str, code: i32 },

    #[error("sampler invariant violated: {0}")]
    SamplerInvariant(&'static str),

    #[error(transparent)]
    Nvme(#[from] NvmeBackendError),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvme_error_display_includes_context() {
        let err = NvmeBackendError::Alignment { required: 4096, got: 8 };
        let msg = format!("{err}");
        assert!(msg.contains("4096"));
        assert!(msg.contains("8"));
    }

    #[test]
    fn inference_error_wraps_nvme() {
        let nvme = NvmeBackendError::WorkerPoolShutdown;
        let infer: InferenceError = nvme.into();
        assert!(matches!(infer, InferenceError::Nvme(_)));
    }
}
