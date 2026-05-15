//! Multi-threaded NVMe I/O pool. Extracted from `mod.rs` as part of
//! P2-C1. The pool is the cleanest sub-system inside the backend
//! because its only outward reference is to `super::PrefetchState`'s
//! `trace_enabled` / `trace` / `layer_status` / `layer_notify` fields
//! — the rest of its behaviour is self-contained.
//!
//! The D1 instrumentation (StreamingCounters + in_flight queue-depth
//! observer) is wired in this module so the next session's P3-B2-iopool
//! unwrap-triage commit operates on a small, focused file.

use std::ffi::c_void;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::io::expert_layout::ExpertTensorType;

use super::{LayerStatus, PrefetchState, TraceEvent};

/// A single unit of I/O work for the pool workers.
pub(crate) struct IoPoolTask {
    /// Regions to pread: (buffer_offset, size, file_offset)
    pub(crate) regions: Vec<(usize, usize, u64)>,
    /// Buffer base pointer
    pub(crate) base: *mut u8,
    /// Phase 8 (max=1 deep dive): upper bound for `offset + size` so
    /// the worker can refuse writes that would overrun `base`. Cores
    /// captured during the max=1 investigation show wild rbx garbage
    /// in IoPool worker stacks, consistent with a stray pread
    /// blasting bytes into adjacent memory (including thread stacks).
    /// `base_limit == 0` disables the check (back-compat for any
    /// future caller that hasn't been migrated).
    pub(crate) base_limit: usize,
    /// Phase 8: label for diagnostics ("layer-N" / "expert-N").
    /// Empty string is allowed but reduces signal in the log.
    pub(crate) tag: &'static str,
    /// Shared completion tracking
    pub(crate) completion: Arc<IoCompletion>,
    /// Step 1 fix: cache entries to mark loaded AFTER the pread for
    /// this task succeeds. Empty for tasks that don't update the
    /// neuron cache (e.g. non-expert-region loads, dense-FFN loads).
    ///
    /// Why this exists: the previous code marked cache entries at
    /// submission time, before the pread had run. A second caller
    /// (e.g. ensure_experts_loaded after a speculative submit_expert_load)
    /// could observe `cache.is_loaded == true` while the slot still
    /// contained stale / uninitialised data and proceed to run compute
    /// on garbage. With deferred marking the cache flag always reflects
    /// "data is in memory" not "data has been requested."
    pub(crate) cache_marks: Vec<(u32, u32, ExpertTensorType)>,
}

// SAFETY: base pointer is a stable posix_memalign allocation shared via IoPool protocol.
// Workers write to non-overlapping regions guaranteed by LoadUnit decomposition.
unsafe impl Send for IoPoolTask {}

/// Tracks completion of a multi-unit layer load.
pub(crate) struct IoCompletion {
    /// Number of remaining tasks. When 0, all tasks are complete.
    pub(crate) remaining: AtomicUsize,
    /// Which layer this load is for.
    pub(crate) layer_idx: u32,
    /// Whether to update LayerStatus::Loaded on completion.
    pub(crate) update_status: bool,
}

/// Shared in-flight counter with deterministic wait-for-zero signaling.
pub(crate) struct IoInFlight {
    count: AtomicU64,
    gate: Mutex<()>,
    zero_cv: Condvar,
}

impl IoInFlight {
    fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            gate: Mutex::new(()),
            zero_cv: Condvar::new(),
        }
    }

    fn increment(&self) {
        self.count.fetch_add(1, Ordering::AcqRel);
    }

    fn decrement(&self) {
        let prev = self.count.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.zero_cv.notify_all();
        }
    }

    fn load(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub(crate) fn wait_zero(&self) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = match self.gate.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        while self.count.load(Ordering::Acquire) != 0 {
            guard = match self.zero_cv.wait(guard) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
    }
}

/// Multi-threaded I/O pool for NVMe reads. Manages worker threads,
/// each with its own F_NOCACHE fd to the model file.
pub struct IoPool {
    /// Channel for submitting tasks (None when pool is stopping).
    pub(crate) tx: Option<std::sync::mpsc::Sender<IoPoolTask>>,
    /// Worker thread handles.
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Per-worker file descriptors (for cleanup).
    worker_fds: Vec<i32>,
    /// Throughput tracking: total bytes loaded by all workers.
    pub bytes_loaded: Arc<AtomicU64>,
    /// Throughput tracking: total load time in nanoseconds.
    pub load_time_ns: Arc<AtomicU64>,
    /// Diagnostic counters (D1). Populated per-pread by every worker;
    /// snapshotted by the bench harness for `phase8_logs/*.json`. Lives
    /// alongside `bytes_loaded` / `load_time_ns` because it captures the
    /// finer-grained signal the §12 binding-constraints diagnosis needs:
    /// per-pread latency, queue depth, and per-tier aggregation.
    pub counters: Arc<crate::telemetry::metrics::StreamingCounters>,
    /// In-flight submission counter. Workers read this for queue-depth
    /// observation in `StreamingCounters::record_pread`. Lossy snapshot
    /// (not a true queue length — that's an mpsc receiver internal) but
    /// good enough to separate "wrong block size" from "wrong parallelism".
    pub(crate) in_flight: Arc<IoInFlight>,
    /// Number of worker threads. Used to convert the per-worker
    /// `load_time_ns` accumulator into an aggregate throughput
    /// (otherwise `bytes / load_time_ns` reports per-worker, not pool).
    num_workers: usize,
}

impl IoPool {
    pub(crate) fn new(
        model_path: &Path,
        num_workers: usize,
        state: Arc<PrefetchState>,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<IoPoolTask>();
        let rx = Arc::new(Mutex::new(rx));

        let bytes_loaded = Arc::new(AtomicU64::new(0));
        let load_time_ns = Arc::new(AtomicU64::new(0));
        let counters = crate::telemetry::metrics::StreamingCounters::new();
        let in_flight = Arc::new(IoInFlight::new());

        let mut worker_fds = Vec::with_capacity(num_workers);
        let mut handles = Vec::with_capacity(num_workers);

        for i in 0..num_workers {
            let file = std::fs::File::open(model_path)?;
            let fd = file.as_raw_fd();
            unsafe {
                // F_NOCACHE on macOS; posix_fadvise(DONTNEED) on Linux.
                #[cfg(target_os = "macos")]
                {
                    libc::fcntl(fd, libc::F_NOCACHE, 1);
                }
                #[cfg(not(target_os = "macos"))]
                {
                    libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
            std::mem::forget(file);
            worker_fds.push(fd);

            let rx = rx.clone();
            let state = state.clone();
            let bytes_loaded = bytes_loaded.clone();
            let load_time_ns = load_time_ns.clone();
            let counters = counters.clone();
            let in_flight = in_flight.clone();

            let handle = std::thread::Builder::new()
                .name(format!("hypura-io-{i}"))
                .spawn(move || {
                    io_worker(fd, rx, state, bytes_loaded, load_time_ns, counters, in_flight)
                })
                .map_err(|e| {
                    anyhow::anyhow!("failed to spawn IoPool worker {i}: {e}")
                })?;
            handles.push(handle);
        }

        tracing::info!("I/O pool started: {} workers", num_workers);

        Ok(Self {
            tx: Some(tx),
            handles,
            worker_fds,
            bytes_loaded,
            load_time_ns,
            counters,
            in_flight,
            num_workers,
        })
    }

    pub fn num_workers(&self) -> usize {
        self.worker_fds.len()
    }

    /// Submit a task. Bumps `in_flight` *before* sending so the
    /// worker-side dequeue can observe an accurate queue depth (the
    /// counter is decremented after pread completion in `io_worker`).
    /// Returns false if the channel is closed (pool stopping).
    pub(crate) fn submit(&self, task: IoPoolTask) -> bool {
        let Some(ref tx) = self.tx else { return false };
        self.in_flight.increment();
        match tx.send(task) {
            Ok(()) => true,
            Err(_) => {
                self.in_flight.decrement();
                false
            }
        }
    }

    /// Measured aggregate throughput in bytes per second across all
    /// workers. The accumulator stores per-worker wall time, so we
    /// divide by `num_workers` to get the aggregate rate (otherwise
    /// 4 saturated workers report 1/4 of the actual rate, which then
    /// makes `adaptive_lookahead` under-shoot the prefetch depth).
    pub fn throughput_bps(&self) -> f64 {
        let bytes = self.bytes_loaded.load(Ordering::Relaxed) as f64;
        let ns = self.load_time_ns.load(Ordering::Relaxed) as f64;
        if ns > 0.0 && self.num_workers > 0 {
            bytes * self.num_workers as f64 / (ns / 1e9)
        } else {
            0.0
        }
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        // Close channel to signal workers to exit
        self.tx.take();

        // Wait for workers to finish
        for (idx, handle) in self.handles.drain(..).enumerate() {
            if let Err(payload) = handle.join() {
                let reason = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_string()
                };
                tracing::error!("IoPool worker {idx} panicked during join: {reason}");
            }
        }

        // Close per-worker fds
        for fd in &self.worker_fds {
            unsafe {
                libc::close(*fd);
            }
        }
    }
}

/// I/O worker thread: pulls tasks from shared channel, executes pread.
fn io_worker(
    fd: i32,
    rx: Arc<Mutex<std::sync::mpsc::Receiver<IoPoolTask>>>,
    state: Arc<PrefetchState>,
    bytes_loaded: Arc<AtomicU64>,
    load_time_ns: Arc<AtomicU64>,
    counters: Arc<crate::telemetry::metrics::StreamingCounters>,
    in_flight: Arc<IoInFlight>,
) {
    loop {
        let task = {
            // invariant: the shared rx mutex is only locked here; any
            // panic during dispatch would poison it and we want the
            // worker to exit cleanly rather than panic-cascade.
            let rx = match rx.lock() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::error!(
                        "IoPool worker exiting: rx mutex poisoned ({:?})",
                        poisoned
                    );
                    return;
                }
            };
            match rx.recv() {
                Ok(task) => task,
                Err(_) => return, // Channel closed
            }
        };

        let queue_depth = in_flight.load() as u32;

        let start = Instant::now();
        let mut total = 0u64;
        let mut all_regions_ok = true;

        for &(offset, size, file_offset) in &task.regions {
            // Phase 8 (max=1 fix): refuse to pread past `task.base_limit`.
            // Without this, a buggy offset (or task whose pool was
            // resized under it) lets pread write into adjacent
            // anonymous-mapped memory, including IoPool worker
            // stacks (sandwiched between pool blocks per core
            // dump §18.1). Skipping the region leaves the
            // tensor data zeroed/stale rather than corrupting
            // unrelated memory, which produces deterministic
            // garbage output instead of nondeterministic SIGSEGV.
            if task.base_limit != 0 {
                let end = offset.saturating_add(size);
                if end > task.base_limit {
                    tracing::error!(
                        "IoPool pread refused (would overrun base): \
                         tag={} offset={} size={} end={} limit={} file_offset={}",
                        task.tag,
                        offset,
                        size,
                        end,
                        task.base_limit,
                        file_offset,
                    );
                    all_regions_ok = false;
                    continue;
                }
            }
            if pread_region(fd, task.base, offset, size, file_offset) {
                total += size as u64;
            } else {
                all_regions_ok = false;
            }
        }

        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let latency_us = elapsed_ns / 1_000;
        bytes_loaded.fetch_add(total, Ordering::Relaxed);
        load_time_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        counters.record_pread(total, latency_us, queue_depth);

        // Step 1 fix: mark cache entries only AFTER the pread succeeded.
        // Skip the mark on partial/refused reads so future callers
        // re-submit instead of computing on stale data.
        if all_regions_ok && !task.cache_marks.is_empty() {
            match state.neuron_cache.lock() {
                Ok(mut cache) => {
                    for &(layer, expert, tt) in &task.cache_marks {
                        let _ = cache.mark_loaded(layer, expert, tt);
                        // Note: we intentionally drop the
                        // mark_loaded eviction return (which previously
                        // drove a MADV_FREE in submit_expert_load_with_status).
                        // The kernel reclaims under pressure regardless; the
                        // submit-side eviction race was the real source of
                        // the lost-cache-bit landmine.
                    }
                }
                Err(_) => {
                    tracing::error!(
                        "IoPool: neuron_cache mutex poisoned at cache-mark for tag={} layer={}",
                        task.tag,
                        task.completion.layer_idx,
                    );
                }
            }
        }

        in_flight.decrement();

        // Decrement completion counter
        let prev = task.completion.remaining.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            if state.trace_enabled.load(Ordering::Relaxed) {
                state.trace.record(TraceEvent::LoadComplete {
                    layer: task.completion.layer_idx,
                    bytes: total,
                    io_ms: elapsed_ns as f64 / 1e6,
                });
            }
            if task.completion.update_status {
                // Last task for this layer — mark complete.
                // Poisoned mutex here is unrecoverable for this worker;
                // log and skip the notify, the wait-side will time out
                // or deadlock at most one layer-load slot.
                match state.layer_status.lock() {
                    Ok(mut status) => {
                        status.insert(task.completion.layer_idx, LayerStatus::Loaded);
                        state.layer_notify.notify_all();
                    }
                    Err(poisoned) => {
                        tracing::error!(
                            "IoPool: layer_status mutex poisoned at layer {} ({:?})",
                            task.completion.layer_idx,
                            poisoned,
                        );
                    }
                }
            }
        }
    }
}

/// Perform pread I/O for a single region. Standalone function used by IoPool workers.
///
/// Returns `true` if the full `size` bytes were read; `false` on any error
/// or short read. Callers that route cache_marks into the worker rely on
/// this return value: a `false` skips the post-IO cache mark so the next
/// `ensure_*` call resubmits rather than computing on stale data.
fn pread_region(fd: i32, base: *mut u8, offset: usize, size: usize, file_offset: u64) -> bool {
    let dst = unsafe { base.add(offset) };
    let mut read = 0usize;
    while read < size {
        let n = unsafe {
            libc::pread(
                fd,
                dst.add(read) as *mut c_void,
                size - read,
                (file_offset + read as u64) as libc::off_t,
            )
        };
        if n > 0 {
            read += n as usize;
            continue;
        }
        if n == 0 {
            // EOF mid-region: file shorter than expected. Hard error.
            tracing::error!(
                "IoPool pread hit unexpected EOF: read={read} of size={size} \
                 file_offset={file_offset}"
            );
            return false;
        }
        // n < 0 — inspect errno.
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) | Some(libc::EAGAIN) => {
                // Transient: retry the remainder.
                continue;
            }
            _ => {
                tracing::error!(
                    "IoPool pread failed: {err} (read={read} of size={size} \
                     file_offset={file_offset})"
                );
                return false;
            }
        }
    }
    true
}
