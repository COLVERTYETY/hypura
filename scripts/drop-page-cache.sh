#!/usr/bin/env bash
# Drop the OS page cache so the next bench run measures cold-path NVMe.
#
# Without this, back-to-back bench runs on the same model produce
# misleadingly high IoPool throughput numbers: the kernel served
# everything from page cache (10-100x faster than the actual pread).
# Comparable cells in a benchmark sweep have to start from the same
# cache state. Run between cells.
#
# Requires sudo. Safe — only clears caches that the OS can reclaim
# on demand anyway; does not affect data integrity.
#
# Usage:
#   ./scripts/drop-page-cache.sh
#
# Or inline in a bench loop:
#   for budget in 8 12 16 20; do
#     ./scripts/drop-page-cache.sh
#     HYPURA_MEMORY_BUDGET_GB=$budget cargo run --release ... bench ...
#   done

set -euo pipefail

if [[ $EUID -ne 0 ]] && ! sudo -n true 2>/dev/null; then
    echo "drop-page-cache: requires sudo (no cached credentials)." >&2
    echo "Run \`sudo -v\` first or invoke as root." >&2
    exit 1
fi

# sync forces dirty pages to disk so they can be evicted from cache.
sync
# 3 = drop pagecache + dentries + inodes.
echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
echo "drop-page-cache: OK"
