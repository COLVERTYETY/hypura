//! End-to-end exercise of the D1 telemetry surface across a tokio
//! broadcast subscriber + the StreamingCounters aggregation path.
//! Substitutes for the plan's `iopool_stress.rs` (deferred to Phase 2
//! once IoPool extraction makes a real stress test cheap to wire).
//!
//! Validates:
//! - TelemetryEmitter.subscribe() receives all 8 event variants.
//! - StreamingCounters aggregate concurrent record_pread / record_pool_*
//!   calls from multiple threads without losing counts.
//! - snapshot() floor-at-1 logic prevents divide-by-zero on empty
//!   counters.

use std::sync::Arc;
use std::thread;

use hypura::scheduler::types::StorageTier;
use hypura::telemetry::metrics::{StreamingCounters, TelemetryEmitter, TelemetryEvent};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn emitter_broadcasts_all_event_variants() {
    let emitter = TelemetryEmitter::new(64);
    let mut rx = emitter.subscribe();

    let events = vec![
        TelemetryEvent::TokenGenerated {
            tok_per_sec: 2.5,
            token: "ok".into(),
        },
        TelemetryEvent::PrefetchStatus {
            hit_rate: 0.9,
            nvme_mbps: 100.0,
        },
        TelemetryEvent::KvCacheUpdate {
            hot_tokens: 256,
            warm_tokens: 1024,
        },
        TelemetryEvent::LayerComputed {
            layer_idx: 3,
            tier: StorageTier::Gpu,
            duration_us: 800,
        },
        TelemetryEvent::TierRead {
            tier: StorageTier::Nvme,
            bytes: 1 << 20,
            latency_us: 200,
        },
        TelemetryEvent::IoPoolRead {
            worker_id: 1,
            bytes: 1 << 20,
            latency_us: 180,
            queue_depth_at_submit: 4,
        },
        TelemetryEvent::ExpertPoolSnapshot {
            token_idx: 7,
            slots_total: 32,
            slots_used: 20,
            hits_in_token: 2,
            evictions_in_token: 1,
            hit_rate_cumulative: 0.85,
        },
        TelemetryEvent::PrefetchSnapshot {
            token_idx: 7,
            lookahead_target: 3,
            lookahead_actual: 2,
            pending_ops: 5,
        },
    ];

    for ev in &events {
        emitter.emit(ev.clone());
    }

    let mut received = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        received.push(ev);
    }
    assert_eq!(
        received.len(),
        events.len(),
        "subscriber missed events: got {}, sent {}",
        received.len(),
        events.len()
    );
}

#[test]
fn concurrent_counters_aggregate_without_loss() {
    let counters = StreamingCounters::new();
    let threads: Vec<_> = (0..8)
        .map(|tid| {
            let c = Arc::clone(&counters);
            thread::spawn(move || {
                for i in 0..1000 {
                    c.record_pread(4096, 50 + (i % 20) as u64, (tid % 4 + 1) as u32);
                    if i % 2 == 0 {
                        c.record_pool_hit();
                    } else {
                        c.record_pool_miss();
                    }
                    if i % 100 == 0 {
                        c.record_pool_admission();
                        c.record_pool_eviction();
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }

    let s = counters.snapshot();
    assert_eq!(s.nvme_preads, 8 * 1000);
    assert_eq!(s.nvme_bytes_read, 8 * 1000 * 4096);
    assert_eq!(s.pool_admissions, 8 * 10);
    assert_eq!(s.pool_evictions, 8 * 10);
    // 4000 hits / 8000 lookups = 0.5
    assert!((s.pool_hit_rate - 0.5).abs() < 1e-9);
    // Queue depth max should be 4 (highest tid%4+1).
    assert_eq!(s.iopool_queue_depth_max, 4);
}

#[test]
fn empty_counters_snapshot_is_well_defined() {
    let c = StreamingCounters::new();
    let s = c.snapshot();
    assert_eq!(s.nvme_bytes_read, 0);
    assert_eq!(s.pool_admissions, 0);
    assert_eq!(s.pool_evictions, 0);
    assert_eq!(s.pool_hit_rate, 0.0);
}
