use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::scheduler::types::StorageTier;

/// Real-time telemetry events emitted during inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TelemetryEvent {
    TokenGenerated {
        tok_per_sec: f64,
        token: String,
    },
    PrefetchStatus {
        hit_rate: f64,
        nvme_mbps: f64,
    },
    KvCacheUpdate {
        hot_tokens: u32,
        warm_tokens: u32,
    },
    LayerComputed {
        layer_idx: u32,
        tier: StorageTier,
        duration_us: u64,
    },
    TierRead {
        tier: StorageTier,
        bytes: u64,
        latency_us: u64,
    },
    /// IoPool worker observation, emitted once per submitted pread.
    /// Aggregated by `StreamingCounters` for the end-of-run summary.
    IoPoolRead {
        worker_id: u32,
        bytes: u64,
        latency_us: u64,
        queue_depth_at_submit: u32,
    },
    /// Per-token expert-pool snapshot. Tracks the eviction + admission
    /// signal needed to diagnose the Mixtral 29%-coverage finding
    /// (findings.md §12).
    ExpertPoolSnapshot {
        token_idx: u32,
        slots_total: u32,
        slots_used: u32,
        hits_in_token: u32,
        evictions_in_token: u32,
        hit_rate_cumulative: f64,
    },
    /// Per-token prefetch driver snapshot. `lookahead_actual` is the
    /// effective lookahead achieved, which may be less than the
    /// configured target if the IoPool is backlogged.
    PrefetchSnapshot {
        token_idx: u32,
        lookahead_target: u32,
        lookahead_actual: u32,
        pending_ops: u32,
    },
}

/// Emitter for telemetry events. Subscribers receive events via broadcast channel.
pub struct TelemetryEmitter {
    tx: broadcast::Sender<TelemetryEvent>,
}

impl TelemetryEmitter {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Self { tx }
    }

    pub fn emit(&self, event: TelemetryEvent) {
        // Ignore errors (no subscribers)
        let _ = self.tx.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TelemetryEvent> {
        self.tx.subscribe()
    }
}

/// Aggregated telemetry for API responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub tokens_per_second: f64,
    pub gpu_bandwidth_utilization: f64,
    pub ram_bandwidth_utilization: f64,
    pub nvme_read_mbps: f64,
    pub prefetch_hit_rate: f64,
    pub kv_cache_hot_tokens: u32,
    pub kv_cache_warm_tokens: u32,
}

/// Atomic counter set for streaming-mode diagnostics.
///
/// Lives next to the IoPool and the expert/neuron cache. All fields are
/// `AtomicU64` so they're cheap to update from the IoPool workers and
/// the eval-callback hot path without locking. The end-of-run
/// `StreamingSummary` snapshots them for JSON export by
/// `hypura bench --trace-json` (planned, item D in the substrate plan).
///
/// These are the metrics that will let the next session diagnose the
/// two binding constraints from findings.md §12:
///   1. Expert pool covers 29% of weights on Mixtral — `pool_evictions`
///      vs `pool_admissions` separates sizing-bug from policy-bug.
///   2. IoPool effective throughput 8 MB/s vs 5.2 GB/s NVMe peak —
///      `nvme_bytes_read` / `nvme_pread_wall_ns` gives the real
///      throughput, and `iopool_queue_depth_sum / iopool_submissions`
///      gives mean queue depth, which separates "wrong block size"
///      from "wrong parallelism".
#[derive(Debug, Default)]
pub struct StreamingCounters {
    // ── NVMe I/O ──
    pub nvme_bytes_read: AtomicU64,
    pub nvme_pread_count: AtomicU64,
    pub nvme_pread_wall_ns: AtomicU64,
    /// Sum of `latency_us` across all preads; divide by count for mean.
    pub nvme_pread_latency_us_sum: AtomicU64,
    /// Max-seen latency. Approximate; `compare_exchange`-based, lossy
    /// under contention but good enough for tail observation.
    pub nvme_pread_latency_us_max: AtomicU64,

    // ── IoPool ──
    pub iopool_submissions: AtomicU64,
    pub iopool_queue_depth_sum: AtomicU64,
    pub iopool_queue_depth_max: AtomicU64,

    // ── Expert / neuron cache ──
    pub pool_hits: AtomicU64,
    pub pool_misses: AtomicU64,
    pub pool_admissions: AtomicU64,
    pub pool_evictions: AtomicU64,

    // ── Prefetch driver ──
    pub prefetch_ops_issued: AtomicU64,
    pub prefetch_ops_wasted: AtomicU64,
    pub prefetch_lookahead_actual_sum: AtomicU64,
    pub prefetch_token_samples: AtomicU64,
}

impl StreamingCounters {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn record_pread(&self, bytes: u64, latency_us: u64, queue_depth: u32) {
        self.nvme_bytes_read.fetch_add(bytes, Ordering::Relaxed);
        self.nvme_pread_count.fetch_add(1, Ordering::Relaxed);
        self.nvme_pread_wall_ns
            .fetch_add(latency_us.saturating_mul(1_000), Ordering::Relaxed);
        self.nvme_pread_latency_us_sum
            .fetch_add(latency_us, Ordering::Relaxed);
        let mut cur = self.nvme_pread_latency_us_max.load(Ordering::Relaxed);
        while latency_us > cur {
            match self.nvme_pread_latency_us_max.compare_exchange_weak(
                cur,
                latency_us,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
        self.iopool_submissions.fetch_add(1, Ordering::Relaxed);
        self.iopool_queue_depth_sum
            .fetch_add(queue_depth as u64, Ordering::Relaxed);
        let mut cur = self.iopool_queue_depth_max.load(Ordering::Relaxed);
        while (queue_depth as u64) > cur {
            match self.iopool_queue_depth_max.compare_exchange_weak(
                cur,
                queue_depth as u64,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    pub fn record_pool_hit(&self) {
        self.pool_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_pool_miss(&self) {
        self.pool_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_pool_admission(&self) {
        self.pool_admissions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_pool_eviction(&self) {
        self.pool_evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prefetch_token(&self, lookahead_actual: u32, ops_issued: u32, ops_wasted: u32) {
        self.prefetch_lookahead_actual_sum
            .fetch_add(lookahead_actual as u64, Ordering::Relaxed);
        self.prefetch_token_samples.fetch_add(1, Ordering::Relaxed);
        self.prefetch_ops_issued
            .fetch_add(ops_issued as u64, Ordering::Relaxed);
        self.prefetch_ops_wasted
            .fetch_add(ops_wasted as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StreamingSummary {
        let preads = self.nvme_pread_count.load(Ordering::Relaxed).max(1);
        let submissions = self.iopool_submissions.load(Ordering::Relaxed).max(1);
        let prefetch_samples = self.prefetch_token_samples.load(Ordering::Relaxed).max(1);
        let hits = self.pool_hits.load(Ordering::Relaxed);
        let misses = self.pool_misses.load(Ordering::Relaxed);
        let pool_lookups = (hits + misses).max(1);

        let bytes = self.nvme_bytes_read.load(Ordering::Relaxed);
        let wall_ns = self.nvme_pread_wall_ns.load(Ordering::Relaxed).max(1);
        let mbps = (bytes as f64 / (1u64 << 20) as f64) / (wall_ns as f64 / 1e9);

        StreamingSummary {
            nvme_bytes_read: bytes,
            nvme_preads: preads,
            nvme_throughput_mbps_aggregate: mbps,
            nvme_pread_latency_us_mean: self.nvme_pread_latency_us_sum.load(Ordering::Relaxed)
                / preads,
            nvme_pread_latency_us_max: self.nvme_pread_latency_us_max.load(Ordering::Relaxed),
            iopool_queue_depth_mean: self.iopool_queue_depth_sum.load(Ordering::Relaxed) as f64
                / submissions as f64,
            iopool_queue_depth_max: self.iopool_queue_depth_max.load(Ordering::Relaxed),
            pool_hit_rate: hits as f64 / pool_lookups as f64,
            pool_admissions: self.pool_admissions.load(Ordering::Relaxed),
            pool_evictions: self.pool_evictions.load(Ordering::Relaxed),
            prefetch_lookahead_actual_mean: self
                .prefetch_lookahead_actual_sum
                .load(Ordering::Relaxed) as f64
                / prefetch_samples as f64,
            prefetch_ops_issued: self.prefetch_ops_issued.load(Ordering::Relaxed),
            prefetch_ops_wasted: self.prefetch_ops_wasted.load(Ordering::Relaxed),
            // Per-layer breakdown is overlayed by the caller (see
            // PrefetchState::streaming_summary), since it lives in
            // NeuronCache, not in the IoPool counters.
            per_layer_hits_misses: std::collections::HashMap::new(),
        }
    }
}

/// Snapshot suitable for JSON export at end of run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingSummary {
    pub nvme_bytes_read: u64,
    pub nvme_preads: u64,
    pub nvme_throughput_mbps_aggregate: f64,
    pub nvme_pread_latency_us_mean: u64,
    pub nvme_pread_latency_us_max: u64,
    pub iopool_queue_depth_mean: f64,
    pub iopool_queue_depth_max: u64,
    pub pool_hit_rate: f64,
    pub pool_admissions: u64,
    pub pool_evictions: u64,
    pub prefetch_lookahead_actual_mean: f64,
    pub prefetch_ops_issued: u64,
    pub prefetch_ops_wasted: u64,
    /// Per-layer breakdown of cache hits and misses. Empty when no
    /// MoE expert-streaming activity happened during the run.
    /// Map: layer_idx -> (hits, misses).
    #[serde(default)]
    pub per_layer_hits_misses: std::collections::HashMap<u32, (u64, u64)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_aggregate_correctly() {
        let c = StreamingCounters::new();
        c.record_pread(1 << 20, 100, 4);
        c.record_pread(1 << 20, 200, 8);
        c.record_pool_hit();
        c.record_pool_hit();
        c.record_pool_miss();
        let s = c.snapshot();
        assert_eq!(s.nvme_preads, 2);
        assert_eq!(s.nvme_bytes_read, 2 * (1u64 << 20));
        assert_eq!(s.nvme_pread_latency_us_mean, 150);
        assert_eq!(s.nvme_pread_latency_us_max, 200);
        assert_eq!(s.iopool_queue_depth_max, 8);
        assert!((s.pool_hit_rate - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_snapshot_does_not_divide_by_zero() {
        let c = StreamingCounters::new();
        let s = c.snapshot();
        assert_eq!(s.nvme_preads, 1); // floor-at-1 in snapshot
        assert_eq!(s.pool_hit_rate, 0.0);
    }
}
