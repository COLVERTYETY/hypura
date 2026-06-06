# Snapshot summary — mixtral_mode2_16gb

Bench exit code: 0
Wall time: 420.1 s
Samples: 678 per-process, 2078 per-thread
Total system RAM: 30.8 GB

## Process memory (RSS / VmSwap / Threads)

```
VmRSS    min: 0.24 GB    max: 20.47 GB
VmPeak   max: 27.62 GB
VmSwap   max: 0.08 GB
Threads  max: 36
```

## Process CPU% (single-core = 100%; 4 P-cores = 400%)

```
mean: 382.2%   peak: 533.5%   trough (excl warmup): 59.7%
```

## Process I/O (cumulative bytes)

```
read_bytes  (kernel-actual): 44.79 GB
write_bytes (kernel-actual): 0.00 GB
rchar       (logical):       429.19 GB
wchar       (logical):       0.00 GB
```

## Page faults

```
minor (no-IO):       11001016
major (required IO): 2318
```

## Top 10 hottest threads (mean instantaneous CPU% across samples)

```

```

## System memory (free / cached / dirty)

```
MemFree  range: 0.22 .. 21.72 GB
Cached   range: 2.25 .. 17.40 GB
Dirty    max:   0.01 GB
```

## NVMe I/O (nvme0n1)

```
mean: 101.8 MB/s read, 1.3 MB/s write
peak: 3161.4 MB/s read, 136.3 MB/s write
samples: 420
```

## Files

- `bench.log` — hypura output
- `system.csv` — per-process timeseries (every 500 ms)
- `threads.csv` — per-thread CPU% (every 2 s)
- `meminfo.csv` — system-wide memory timeseries
- `iostat.log` — raw iostat -dxy output for nvme0n1
