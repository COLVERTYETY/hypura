# Snapshot summary — gemma_smoke5

Bench exit code: 0
Wall time: 4.0 s
Samples: 7 per-process, 1 per-thread
Total system RAM: 30.8 GB

## Process memory (RSS / VmSwap / Threads)

```
VmRSS    min: 0.10 GB    max: 0.97 GB
VmPeak   max: 3.09 GB
VmSwap   max: 0.00 GB
Threads  max: 25
```

## Process CPU% (single-core = 100%; 4 P-cores = 400%)

```
mean: 375.4%   peak: 394.9%   trough (excl warmup): 282.2%
```

## Process I/O (cumulative bytes)

```
read_bytes  (kernel-actual): 0.00 GB
write_bytes (kernel-actual): 0.00 GB
rchar       (logical):       0.01 GB
wchar       (logical):       0.00 GB
```

## Page faults

```
minor (no-IO):       67964
major (required IO): 0
```

## Top 10 hottest threads (mean instantaneous CPU% across samples)

```

```

## System memory (free / cached / dirty)

```
MemFree  range: 14.73 .. 14.92 GB
Cached   range: 10.05 .. 10.06 GB
Dirty    max:   0.00 GB
```

## NVMe I/O (nvme0n1)

```
mean: 0.1 MB/s read, 0.5 MB/s write
peak: 0.2 MB/s read, 1.4 MB/s write
samples: 3
```

## Files

- `bench.log` — hypura output
- `system.csv` — per-process timeseries (every 500 ms)
- `threads.csv` — per-thread CPU% (every 2 s)
- `meminfo.csv` — system-wide memory timeseries
- `iostat.log` — raw iostat -dxy output for nvme0n1
