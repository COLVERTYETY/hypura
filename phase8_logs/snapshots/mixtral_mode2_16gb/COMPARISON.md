# Hypura claims vs system ground truth — Mixtral 16 GB Mode 2

Run config: `HYPURA_MEMORY_BUDGET_GB=16 HYPURA_MOE_RESIDENT=on`,
Mixtral 8x7B Q3_K_M, 2048-token prefill + 128-token decode, wrapped by
`scripts/bench-with-snapshot.sh`.

## Memory: Hypura under-reports actual RSS

| Quantity                                | Hypura claim   | System truth | Verdict        |
|-----------------------------------------|---------------:|-------------:|----------------|
| `HYPURA_MEMORY_BUDGET_GB`               |       16.0 GB  | (input knob) |                |
| Memory budget "committed" (Hypura log)  |        4.3 GB  |        n/a   | excludes pool / resident MoE |
| Expert pool                             |        5.8 GB  |        n/a   | claimed alloc  |
| Resident MoE                            |       11.5 GB  |        n/a   | claimed alloc  |
| Sum of Hypura-claimed allocations       | **21.6 GB**    |        n/a   | already > 16 GB budget knob |
| Process VmRSS max                       |          n/a   | **20.5 GB**  | actually used  |
| Process VmPeak                          |          n/a   | **27.6 GB**  | includes load buffer transient |
| Process VmSwap                          |          n/a   |       0.08 GB | basically zero |
| System MemFree min                      |          n/a   |       0.22 GB | dangerously close to OOM |

**Findings:**

1. **`HYPURA_MEMORY_BUDGET_GB=16` does NOT bound actual RSS to 16 GB.**
   The runtime sums to 21.6 GB of claimed allocations (5.8 pool +
   11.5 resident MoE + ~4.3 GPU/KV/Metal/OS), and RSS hits 20.5 GB.
   The budget knob caps the placement-solver's planning input, not the
   runtime allocation. **This is the user's observation about
   "memory lower than budget" inverted**: in fact, Hypura uses MORE
   memory than the budget suggests because resident MoE was added on
   top.
2. **MemFree dropped to 0.22 GB at the low point** with the 30.8 GB
   host. The system was at the very edge of OOM. Page cache was
   compressed to 2.25 GB at its minimum. This is the danger zone the
   `HYPURA_EXPERT_POOL_BUDGET_GB` knob was supposed to prevent — we
   should add an analogous `HYPURA_MOE_RESIDENT_BUDGET_GB` enforcement
   that respects the total budget knob.
3. **VmSwap = 0.08 GB**: not paging to disk, just consuming
   anonymous memory until headroom runs out.

## CPU: aggregate good, but I/O workers underutilised

| Quantity                                | Hypura claim       | System truth          | Verdict |
|-----------------------------------------|--------------------|-----------------------|---------|
| Worker thread count (IoPool)            | 4                  | 4 (hypura-io-0..3)    | matches |
| Total compute threads                   | 4 (n_threads)      | 1 active inference thread + 4 IoPool + 11 idle tokio workers + 16 ggml/MKL threads | hidden MKL fan-out |
| Aggregate process CPU% (mean)           | not reported       | **382%**              | 3.8 of 4 P-cores busy on average |
| Aggregate CPU% peak                     | not reported       | **534%**              | briefly using E-cores too |
| Aggregate CPU% trough (excl warmup)     | not reported       | **60%**               | extended periods of < 1 core busy |
| IoPool worker per-thread CPU% (mean)    | not reported       | **22-25%** each       | each worker ~ 1/4 core, I/O-bound |
| IoPool worker per-thread CPU% (peak)    | not reported       | **48-49%** each       | never above half a core — never CPU-bound |
| Main inference thread CPU% (mean)       | not reported       | **88%**               | < 1 core continuously busy |

**Findings:**

1. **IoPool workers are I/O-bound, not CPU-bound.** Each of the 4
   workers averages 22-25% CPU, peaking at 48-49%. Net IoPool CPU
   consumption is ~1 full core across all 4 workers. The user's
   intuition that "CPU usage is lower than expected" matches reality
   if the expectation was "4 workers should each show 100% CPU." They
   never do because pread blocks waiting for NVMe.
2. **Compute throughput is bounded by single-thread inference orchestration,
   fanning out to MKL/OpenMP for the heavy matmul.** The main
   `tokio-rt-worker` thread runs at 88% on average; MKL spawns 16
   helper threads (visible in the threads CSV at tids 950160-950172
   with comm `tokio-rt-worker`) that each carry ~3-4% sustained.
3. **The 60% trough is the dangerous datapoint.** At its lowest, the
   bench process was using 0.6 cores. That's a period where compute
   was waiting on something (probably I/O — the IoPool's `drain_io`
   barrier or a synchronous expert load). Worth investigating in a
   future profile run with a tighter sample interval.

## I/O: logical 10x kernel, NVMe peaked correctly

| Quantity                                | Hypura claim                        | System truth               | Verdict |
|-----------------------------------------|-------------------------------------|----------------------------|---------|
| IoPool throughput (aggregate)           | **4.06 GB/s** (155.9 GB / 38.4 s)   | n/a                        |         |
| IoPool total bytes read                 | 155.9 GB                            | n/a                        |         |
| Bench summary NVMe throughput aggregate | 3457 MB/s (387.8 GB / 8160 preads)  | n/a                        |         |
| Process `rchar` (logical read)          | n/a                                 | **429 GB** in 420 s        | 1.02 GB/s logical |
| Process `read_bytes` (kernel-actual)    | n/a                                 | **44.8 GB** in 420 s       | 0.11 GB/s actual NVMe |
| NVMe peak read (iostat)                 | n/a                                 | **3161 MB/s** (single sec) | matches Hypura's 3.5 GB/s peak |
| NVMe mean read (iostat)                 | n/a                                 | 102 MB/s                   | 0.1 GB/s sustained |
| Major page faults                       | n/a                                 | 2,318                      | very few unexpected NVMe reads |
| Minor page faults                       | n/a                                 | 11,001,016                 | normal demand-paging within mmap |

**Findings:**

1. **Hypura's "I/O pool throughput 4.06 GB/s" is per-worker-time
   aggregated, not wall-clock.** The system says actual NVMe averaged
   102 MB/s. The 40x discrepancy is because Hypura accumulates
   per-worker time (4 workers × concurrent waits all credited to "load
   time"), which we DID fix in an earlier sprint by dividing by
   num_workers — but the metric is still misleading for a user
   comparing against `iostat`. NVMe device peak rate 3.16 GB/s lines
   up with Hypura's burst rate (3457 MB/s aggregate during heavy
   loads); average NVMe usage is far lower because most of the
   run-time is decode-compute, not I/O.
2. **`rchar` 429 GB ÷ `read_bytes` 44.8 GB = 9.6x page-cache hit
   rate.** Despite `posix_fadvise(DONTNEED)` on the IoPool fds,
   90%+ of logical reads come from kernel page cache (the resident
   MoE buffer's first load populated it, and subsequent reads hit
   warm cache). This means our IntelUmaV1 calibration (1.41 GB/s
   scattered) overestimates the cost for warm-cache cells.
3. **Pool admissions (4,236) × ~10 MB per admit ≈ 40 GB.** Close to
   the 44.8 GB `read_bytes` figure. Self-consistent.

## Threads: 4 IoPool + 1 main + 11 tokio reserve + 16 MKL helpers + small fry = ~36

| Source                  | Count | Mean CPU%   | Role                                   |
|-------------------------|------:|------------:|----------------------------------------|
| `tokio-rt-worker` main  |     1 |        88   | hypura inference + eval_callback orchestration |
| `hypura-io-N`           |     4 |     22-25   | IoPool blocking pread workers          |
| `tokio-rt-worker` extra |    11 |       3-4   | tokio runtime reserve (idle most of time) |
| MKL/OMP helpers         |    16 |       3-9   | matmul fan-out from MKL BLAS           |
| Other (tracing, etc.)   |   ~4  |       < 1   | misc                                   |

Hypura's claimed worker count (4) matches the system. Hidden in the
system view are the **16 MKL OpenMP helpers** that do the actual
heavy matmul — these are invisible to Hypura's telemetry but consume
real CPU.

## Concrete actions

1. **`HYPURA_MEMORY_BUDGET_GB` should be enforced as a total RSS
   target, not just a placement-input.** Today the user sets `=16`
   and Hypura silently allocates 21+ GB of anonymous memory. The
   resident-MoE auto-sizing calculation needs to include the pool
   reservation AND respect the budget knob. This is the same class
   of bug we already fixed for `total_physical_memory()`; the fix
   has to extend through resident-MoE.
2. **Add "ground-truth" delta to bench output**: have the bench
   harness shell out to `cat /proc/self/status` at end of run and
   print `claimed_total` vs `actual_VmHWM`. A one-line discrepancy
   warning when delta > 10%.
3. **The `60%` CPU trough` warrants investigation.** Re-run with a
   higher sample frequency (`SAMPLE_MS=100`) to identify exactly when
   compute idled. Likely a drain_io stall or a synchronous
   ensure_experts_loaded blocking on the IoPool queue.
4. **`tokio_rt_worker` thread name is a bug in the snapshot script's
   comm parsing** — that's actually `tokio-runtime-worker` truncated
   by kernel's 15-char comm limit. Pre-existing kernel behaviour, not
   a script bug, but worth noting.

## Raw artefacts (in the snapshot dir)

- `bench.log` — hypura output for this run.
- `system.csv` — per-process metrics every 500 ms (678 samples).
- `threads.csv` — per-thread CPU% every 2 s (2,078 samples).
- `meminfo.csv` — system-wide memory every 500 ms.
- `iostat.log` — `iostat -dxy nvme0n1 1` raw output.
- `summary.md` — quick-look summary from the wrapper.
