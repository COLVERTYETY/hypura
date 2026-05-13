//! Public types for the NVMe-tier backend module. Extracted from
//! `mod.rs` as part of P2-C1 — these types have no behavioural code
//! attached and were straightforward to lift verbatim.

use std::sync::Mutex;
use std::time::Instant;

/// Metadata about a tensor in our custom buffer.
#[derive(Debug, Clone)]
pub struct TensorLocation {
    pub offset_in_buffer: usize,
    pub size: usize,
    pub file_offset: u64,
    pub layer_index: Option<u32>,
}

/// Status of a layer's tensor data in physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStatus {
    NotLoaded,
    Loading,
    Loaded,
}

/// Message types for prefetch requests (high-level API).
pub enum PrefetchRequest {
    /// Load an entire layer's data from NVMe.
    Layer(u32),
    /// Load specific expert slices for a layer (speculative prefetch).
    ExpertSlices {
        layer_idx: u32,
        expert_ids: Vec<u32>,
    },
}

/// Trace event for I/O timeline analysis.
#[derive(Debug, Clone)]
pub enum TraceEvent {
    /// ensure_layer_loaded found the layer already loaded (no I/O wait).
    LayerHit(u32),
    /// ensure_layer_loaded had to wait for I/O to complete.
    LayerStall { layer: u32, wait_ms: f64 },
    /// I/O pool completed loading a layer.
    LoadComplete { layer: u32, bytes: u64, io_ms: f64 },
    /// Layer pages released via MADV_FREE.
    Released(u32),
    /// ctx.decode completed for one token.
    DecodeComplete { decode_ms: f64 },
}

/// Collects timestamped trace events during inference for post-hoc analysis.
pub struct IoTrace {
    start: Instant,
    pub(crate) events: Mutex<Vec<(f64, TraceEvent)>>,
}

impl IoTrace {
    pub(crate) fn new() -> Self {
        Self {
            start: Instant::now(),
            events: Mutex::new(Vec::with_capacity(4096)),
        }
    }

    pub(crate) fn record(&self, event: TraceEvent) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.0;
        self.events.lock().unwrap().push((ms, event));
    }
}
