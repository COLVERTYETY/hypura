#!/usr/bin/env bash
# Driver for nvme_iopool_sweep.c. Sweeps N workers across {1,2,4,8,16}
# on a 10 GB synthetic random file (or the file supplied as $1).
#
# Total bytes per N is held constant (~5 GB) so the sweep compares
# throughput at matched volume.

set -eo pipefail

FILE=${1:-/tmp/io_10gb.bin}
BIN=$(dirname "$0")/nvme_iopool_sweep
SRC=$(dirname "$0")/nvme_iopool_sweep.c

if [[ ! -x $BIN || $SRC -nt $BIN ]]; then
    cc -O2 -pthread "$SRC" -o "$BIN"
fi

if [[ ! -f $FILE ]]; then
    echo "Creating 10 GB synthetic file at $FILE ..."
    dd if=/dev/urandom of="$FILE" bs=1M count=10240 status=none
fi

# Per-N target: ~5 GB total reads -> reads_per_worker = 5GB / 50MB / N = 100 / N.
echo "Sweep on $FILE ($(du -h "$FILE" | cut -f1))"
echo "Workload: 50 MB random preads, ~5 GB total per N"
echo "---"
for N in 1 2 4 8 16; do
    M=$((100 / N))
    [[ $M -lt 1 ]] && M=1
    "$BIN" "$FILE" "$N" "$M"
done
