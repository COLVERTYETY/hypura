#!/usr/bin/env bash
# bench-with-snapshot.sh — wrap a hypura command with system-truth sampling
#
# Purpose: validate hypura's internal telemetry against what the kernel and
# CPU actually see. Hypura reports its own pool sizing, throughput, and hit
# rates — but htop / /proc are the source of truth for what really happened.
# When the two diverge (e.g. RSS below the claimed memory budget, CPU% on
# threads we expected to be busy), the discrepancy IS the finding.
#
# Usage:
#   ./scripts/bench-with-snapshot.sh <label> <hypura_cmd...>
#
# Example:
#   ./scripts/bench-with-snapshot.sh mixtral_16gb_mode2 \
#     target/release/hypura bench /path/to/mixtral.gguf \
#     --prompt-tokens 2048 --max-tokens 128 --force
#
# Env knobs:
#   BENCH_SNAPSHOT_DIR    output directory (default phase8_logs/snapshots)
#   SAMPLE_MS             per-process sample interval ms (default 500)
#                         Use SAMPLE_MS=100 to localise CPU troughs:
#                           SAMPLE_MS=100 ./scripts/bench-with-snapshot.sh ...
#                         At 100 ms you can see per-token boundaries vs drain_io
#                         stalls. Correlate "cpu_pct < 100" windows in system.csv
#                         with "drain_io stall: X ms" lines in bench.log
#                         (requires HYPURA_LOG=debug) to confirm audit R2 blocker.
#   THREAD_SAMPLE_S       per-thread sample interval s (default 2)
#   NVME_DEV              storage device to monitor (default nvme0n1)
#
# Emits, all under $BENCH_SNAPSHOT_DIR/$LABEL/:
#   bench.log         hypura stdout+stderr (combined)
#   system.csv        per-process sample timeseries (RSS, VmSwap, threads, CPU%, IO bytes)
#   threads.csv       per-thread CPU% sample timeseries
#   meminfo.csv       system-wide MemFree / Cached / SwapUsed / Dirty
#   iostat.log        raw iostat -dx output for the NVMe device
#   summary.md        markdown summary readable in 30s

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <label> <hypura_cmd...>" >&2
    exit 1
fi

LABEL="$1"
shift
OUTDIR_BASE="${BENCH_SNAPSHOT_DIR:-phase8_logs/snapshots}"
OUTDIR="$OUTDIR_BASE/$LABEL"
SAMPLE_MS="${SAMPLE_MS:-500}"
THREAD_SAMPLE_S="${THREAD_SAMPLE_S:-2}"
NVME_DEV="${NVME_DEV:-nvme0n1}"

mkdir -p "$OUTDIR"
BENCH_LOG="$OUTDIR/bench.log"
SYS_CSV="$OUTDIR/system.csv"
THREADS_CSV="$OUTDIR/threads.csv"
MEMINFO_CSV="$OUTDIR/meminfo.csv"
IOSTAT_LOG="$OUTDIR/iostat.log"
SUMMARY="$OUTDIR/summary.md"

SAMPLE_SEC=$(awk "BEGIN{print $SAMPLE_MS/1000}")
CLK_TCK=$(getconf CLK_TCK)

# Headers
echo "wall_s,rss_kb,vsz_kb,vmswap_kb,vmpeak_kb,threads,cpu_pct,read_bytes,write_bytes,rchar,wchar,minor_faults,major_faults" >"$SYS_CSV"
echo "wall_s,tid,comm,cpu_pct" >"$THREADS_CSV"
echo "wall_s,mem_total_kb,mem_free_kb,mem_avail_kb,buffers_kb,cached_kb,swap_total_kb,swap_free_kb,dirty_kb" >"$MEMINFO_CSV"

# Launch the bench under measurement.
echo "snapshot wrapper: launching $*" | tee -a "$BENCH_LOG"
"$@" >>"$BENCH_LOG" 2>&1 &
PID=$!
trap "kill $PID 2>/dev/null || true" EXIT

# Wait briefly for /proc/$PID to materialise (Rust startup + dlopen)
sleep 0.2
if ! [[ -d /proc/$PID ]]; then
    echo "snapshot wrapper: PID $PID not visible in /proc; benched command failed early" >&2
    wait $PID || true
    exit 1
fi
echo "snapshot wrapper: PID=$PID, sampling every ${SAMPLE_MS}ms, threads every ${THREAD_SAMPLE_S}s"

# iostat in background — one line per device per second.
iostat -dxy "$NVME_DEV" 1 >"$IOSTAT_LOG" 2>&1 &
IOSTAT_PID=$!

# CPU% computed from /proc/$PID/stat (utime + stime) deltas relative to wall.
# /proc/$PID/stat fields 14 (utime) + 15 (stime) are jiffies; divide by CLK_TCK
# for seconds. CPU% = (delta_cpu_s / delta_wall_s) * 100.
START_NS=$(date +%s%N)
LAST_NS=$START_NS
LAST_CPU=""        # empty = "no previous observation yet"
LAST_THREAD_T=-1   # ensure the first iteration samples threads
declare -A LAST_THREAD_CPU=()

while kill -0 "$PID" 2>/dev/null; do
    NOW_NS=$(date +%s%N)
    WALL_S=$(awk "BEGIN{printf \"%.3f\", ($NOW_NS - $START_NS)/1e9}")
    DELTA_S=$(awk "BEGIN{printf \"%.6f\", ($NOW_NS - $LAST_NS)/1e9}")
    LAST_NS=$NOW_NS

    # Per-process accounting. The kill -0 check above can pass and then
    # the process exits before we read /proc — suppress those races with
    # `2>/dev/null` and a single bulk awk that handles missing files.
    STATUS_RAW=$(cat /proc/$PID/status 2>/dev/null || true)
    if [[ -n "$STATUS_RAW" ]]; then
        eval "$(echo "$STATUS_RAW" | awk '
            /^VmRSS:/   {printf "RSS=%s; ", $2}
            /^VmSize:/  {printf "VSZ=%s; ", $2}
            /^VmSwap:/  {printf "VMSWAP=%s; ", $2}
            /^VmPeak:/  {printf "VMPEAK=%s; ", $2}
            /^Threads:/ {printf "THREADS=%s; ", $2}
        ')"
        : "${RSS:=0}" "${VSZ:=0}" "${VMSWAP:=0}" "${VMPEAK:=0}" "${THREADS:=0}"
    else
        # Process has exited between the kill -0 check and now — break.
        break
    fi

    # CPU% from stat utime+stime delta.
    STAT=$(cat /proc/$PID/stat 2>/dev/null || echo "")
    if [[ -n "$STAT" ]]; then
        # Fields 14 = utime, 15 = stime (jiffies). Skip the comm field that
        # can contain spaces by extracting everything after the last ')'.
        AFTER=${STAT##*) }
        # AFTER now starts with state field (field 3); fields 14 and 15 in
        # original numbering = fields 12 and 13 in AFTER (0-based: 11, 12).
        read -r -a F <<<"$AFTER"
        UTIME=${F[11]:-0}
        STIME=${F[12]:-0}
        CPU_JIFFIES=$((UTIME + STIME))
        if [[ -z "$LAST_CPU" ]]; then
            # First observation — accumulator is "since process start",
            # would give a nonsense rate. Record and continue without
            # emitting CPU%; sub-second startup blip is the cost.
            LAST_CPU=$CPU_JIFFIES
            CPU_PCT="0.0"
        else
            DELTA_CPU=$((CPU_JIFFIES - LAST_CPU))
            LAST_CPU=$CPU_JIFFIES
            CPU_PCT=$(awk "BEGIN{
                if ($DELTA_S > 0) printf \"%.1f\", ($DELTA_CPU / $CLK_TCK / $DELTA_S) * 100;
                else printf \"0.0\";
            }")
        fi
    else
        CPU_PCT=0
    fi

    # IO accounting.
    IO_RAW=$(cat /proc/$PID/io 2>/dev/null || true)
    if [[ -n "$IO_RAW" ]]; then
        eval "$(echo "$IO_RAW" | awk '
            /^read_bytes/  {printf "READ_BYTES=%s; ", $2}
            /^write_bytes/ {printf "WRITE_BYTES=%s; ", $2}
            /^rchar/       {printf "RCHAR=%s; ", $2}
            /^wchar/       {printf "WCHAR=%s; ", $2}
        ')"
        : "${READ_BYTES:=0}" "${WRITE_BYTES:=0}" "${RCHAR:=0}" "${WCHAR:=0}"
    else
        READ_BYTES=0; WRITE_BYTES=0; RCHAR=0; WCHAR=0
    fi

    # Page faults (from STAT we already read).
    MINFLT=${F[7]:-0}
    MAJFLT=${F[9]:-0}

    echo "$WALL_S,$RSS,$VSZ,$VMSWAP,$VMPEAK,$THREADS,$CPU_PCT,$READ_BYTES,$WRITE_BYTES,$RCHAR,$WCHAR,$MINFLT,$MAJFLT" >>"$SYS_CSV"

    # System-wide memory — single read of meminfo, parse all fields at once.
    MEMINFO_RAW=$(cat /proc/meminfo 2>/dev/null || true)
    if [[ -n "$MEMINFO_RAW" ]]; then
        eval "$(echo "$MEMINFO_RAW" | awk '
            /^MemTotal:/     {printf "MT=%s; ", $2}
            /^MemFree:/      {printf "MF=%s; ", $2}
            /^MemAvailable:/ {printf "MA=%s; ", $2}
            /^Buffers:/      {printf "BUF=%s; ", $2}
            /^Cached:/       {printf "CACHE=%s; ", $2}
            /^SwapTotal:/    {printf "ST=%s; ", $2}
            /^SwapFree:/     {printf "SF=%s; ", $2}
            /^Dirty:/        {printf "DIRTY=%s; ", $2}
        ')"
        : "${MT:=0}" "${MF:=0}" "${MA:=0}" "${BUF:=0}" "${CACHE:=0}" "${ST:=0}" "${SF:=0}" "${DIRTY:=0}"
        echo "$WALL_S,$MT,$MF,$MA,$BUF,$CACHE,$ST,$SF,$DIRTY" >>"$MEMINFO_CSV"
    fi

    # Per-thread snapshot at a coarser cadence. We read /proc/$PID/task/*/stat
    # directly and compute instantaneous CPU% from utime+stime deltas (not
    # the cumulative-since-start that `ps -L` returns). The diff is critical:
    # ps says "thread X has used 200% CPU on average over its lifetime" which
    # is useless if the thread was hot for 5s and idle for 100s. The /proc
    # delta gives "thread X is using 95% of a core RIGHT NOW".
    THREAD_T=$(awk "BEGIN{printf \"%d\", $WALL_S / $THREAD_SAMPLE_S}")
    if [[ $THREAD_T -gt $LAST_THREAD_T ]]; then
        LAST_THREAD_T=$THREAD_T
        if [[ -d /proc/$PID/task ]]; then
            for TID_DIR in /proc/$PID/task/*; do
                [[ -r "$TID_DIR/stat" ]] || continue
                TID=$(basename "$TID_DIR")
                TSTAT=$(cat "$TID_DIR/stat" 2>/dev/null || continue)
                TAFTER=${TSTAT##*) }
                read -r -a TF <<<"$TAFTER"
                TUTIME=${TF[11]:-0}
                TSTIME=${TF[12]:-0}
                TCPU=$((TUTIME + TSTIME))
                # /proc/PID/task/TID/comm is the thread name only (one line).
                COMM=$(cat "$TID_DIR/comm" 2>/dev/null || echo "?")
                COMM="${COMM// /_}"
                COMM="${COMM%$'\n'}"
                # Strip CR/whitespace just to be safe.
                COMM="${COMM%[$'\t\r ']}"
                PREV_INDICATOR=${LAST_THREAD_CPU[$TID]:-unset}
                LAST_THREAD_CPU[$TID]=$TCPU
                # Skip the first observation of a TID — the accumulator
                # counts jiffies since thread creation, so dividing by the
                # sample interval would produce a nonsense number. Subsequent
                # samples have a clean delta from the previous sample.
                if [[ "$PREV_INDICATOR" == "unset" ]]; then
                    continue
                fi
                DELTA_TC=$((TCPU - PREV_INDICATOR))
                # Sample interval is THREAD_SAMPLE_S since we throttle there.
                TPCT=$(awk "BEGIN{printf \"%.1f\", ($DELTA_TC / $CLK_TCK / $THREAD_SAMPLE_S) * 100}")
                # Filter near-zero noise.
                if (( $(awk "BEGIN{print ($TPCT > 0.5)}") )); then
                    echo "$WALL_S,$TID,$COMM,$TPCT" >>"$THREADS_CSV"
                fi
            done
        fi
    fi

    sleep "$SAMPLE_SEC"
done

# Stop iostat
kill "$IOSTAT_PID" 2>/dev/null || true
wait "$IOSTAT_PID" 2>/dev/null || true

# Wait for bench to fully exit and collect rc.
wait "$PID"
BENCH_RC=$?
trap - EXIT

# ---------------------------------------------------------------------------
# Generate the summary markdown by post-processing the CSVs.
# ---------------------------------------------------------------------------

ELAPSED=$(awk "BEGIN{printf \"%.1f\", ($(date +%s%N) - $START_NS)/1e9}")
TOTAL_RAM_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)

cat >"$SUMMARY" <<EOF
# Snapshot summary — $LABEL

Bench exit code: $BENCH_RC
Wall time: ${ELAPSED} s
Samples: $(($(wc -l <"$SYS_CSV") - 1)) per-process, $(($(wc -l <"$THREADS_CSV") - 1)) per-thread
Total system RAM: $(awk "BEGIN{printf \"%.1f\", $TOTAL_RAM_KB/1024/1024}") GB

## Process memory (RSS / VmSwap / Threads)

\`\`\`
$(awk -F, 'NR>1{
    if ($2+0 > rmax) rmax=$2+0;
    if ($4+0 > smax) smax=$4+0;
    if ($5+0 > vpmax) vpmax=$5+0;
    if ($6+0 > tmax) tmax=$6+0;
    if (NR==2) {rmin=$2+0}
    if ($2+0 < rmin && $2+0 > 0) rmin=$2+0;
}
END {
    printf "VmRSS    min: %.2f GB    max: %.2f GB\n", rmin/1024/1024, rmax/1024/1024;
    printf "VmPeak   max: %.2f GB\n", vpmax/1024/1024;
    printf "VmSwap   max: %.2f GB\n", smax/1024/1024;
    printf "Threads  max: %d\n", tmax;
}' "$SYS_CSV")
\`\`\`

## Process CPU% (single-core = 100%; 4 P-cores = 400%)

\`\`\`
$(awk -F, 'NR>2 {
    sum += $7; n++;
    if ($7+0 > peak) peak=$7+0;
    if (NR>10 && $7+0 < trough && $7+0>0) trough=$7+0;
}
NR==3 {trough=$7+0}
END {
    if (n>0) printf "mean: %.1f%%   peak: %.1f%%   trough (excl warmup): %.1f%%\n", sum/n, peak, trough;
}' "$SYS_CSV")
\`\`\`

## Process I/O (cumulative bytes)

\`\`\`
$(awk -F, 'NR>1{
    if ($8+0 > rmax) rmax=$8+0;
    if ($9+0 > wmax) wmax=$9+0;
    if ($10+0 > rcmax) rcmax=$10+0;
    if ($11+0 > wcmax) wcmax=$11+0;
}
END {
    printf "read_bytes  (kernel-actual): %.2f GB\n", rmax/1e9;
    printf "write_bytes (kernel-actual): %.2f GB\n", wmax/1e9;
    printf "rchar       (logical):       %.2f GB\n", rcmax/1e9;
    printf "wchar       (logical):       %.2f GB\n", wcmax/1e9;
}' "$SYS_CSV")
\`\`\`

## Page faults

\`\`\`
$(awk -F, 'NR>1{
    if ($12+0 > mn) mn=$12+0;
    if ($13+0 > mj) mj=$13+0;
}
END {
    printf "minor (no-IO):       %d\n", mn;
    printf "major (required IO): %d\n", mj;
}' "$SYS_CSV")
\`\`\`

## Top 10 hottest threads (mean instantaneous CPU% across samples)

\`\`\`
$(awk -F, 'NR>1{
    key=sprintf("tid=%-7s comm=%s", $2, $3);
    cnt[key]++;
    sum[key]+=$4;
    if ($4+0 > peak[key]) peak[key]=$4+0;
}
END {
    printf "%-6s  %-6s  %s\n", "mean%", "peak%", "thread";
    printf "%-6s  %-6s  %s\n", "-----", "-----", "------";
    for (k in sum) {
        line = sprintf("%-6.1f  %-6.1f  %s", sum[k]/cnt[k], peak[k], k);
        out[NR++] = sprintf("%012.4f %s", -(sum[k]/cnt[k]), line);
    }
    n = asort(out);
    shown = 0;
    for (i = 1; i <= n && shown < 10; i++) {
        sub(/^[0-9.\-]+ /, "", out[i]);
        print out[i];
        shown++;
    }
}' "$THREADS_CSV")
\`\`\`

## System memory (free / cached / dirty)

\`\`\`
$(awk -F, 'NR>1{
    if (NR==2) {fmax=$3+0; fmin=$3+0; cmax=$6+0; cmin=$6+0; dmax=$9+0}
    if ($3+0 > fmax) fmax=$3+0; if ($3+0 < fmin) fmin=$3+0;
    if ($6+0 > cmax) cmax=$6+0; if ($6+0 < cmin) cmin=$6+0;
    if ($9+0 > dmax) dmax=$9+0;
}
END {
    printf "MemFree  range: %.2f .. %.2f GB\n", fmin/1024/1024, fmax/1024/1024;
    printf "Cached   range: %.2f .. %.2f GB\n", cmin/1024/1024, cmax/1024/1024;
    printf "Dirty    max:   %.2f GB\n", dmax/1024/1024;
}' "$MEMINFO_CSV")
\`\`\`

## NVMe I/O ($NVME_DEV)

\`\`\`
$(awk 'NR>3 && NF>=15 && $1=="'$NVME_DEV'"{
    rkbs=$3+0; wkbs=$9+0; rmbs=rkbs/1024; wmbs=wkbs/1024;
    if (rmbs>peakr) peakr=rmbs;
    if (wmbs>peakw) peakw=wmbs;
    sumr+=rmbs; sumw+=wmbs; n++;
}
END {
    if (n>0) printf "mean: %.1f MB/s read, %.1f MB/s write\npeak: %.1f MB/s read, %.1f MB/s write\nsamples: %d\n", sumr/n, sumw/n, peakr, peakw, n;
}' "$IOSTAT_LOG")
\`\`\`

## Files

- \`bench.log\` — hypura output
- \`system.csv\` — per-process timeseries (every ${SAMPLE_MS} ms)
- \`threads.csv\` — per-thread CPU% (every ${THREAD_SAMPLE_S} s)
- \`meminfo.csv\` — system-wide memory timeseries
- \`iostat.log\` — raw iostat -dxy output for $NVME_DEV
EOF

echo
echo "===== snapshot complete ====="
echo "Bench exit code: $BENCH_RC"
echo "Summary:         $SUMMARY"
echo "Per-process:     $SYS_CSV"
echo "Per-thread:      $THREADS_CSV"
echo "Meminfo:         $MEMINFO_CSV"
echo "iostat:          $IOSTAT_LOG"
echo "Bench log:       $BENCH_LOG"
echo

cat "$SUMMARY"

exit $BENCH_RC
