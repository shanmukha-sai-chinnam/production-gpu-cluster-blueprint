#!/usr/bin/env bash
set -euo pipefail

# Bootstrap host CPU frequency governor, Transparent Huge Pages, and explicit 2MiB HugePages
# for GPU compute nodes running pinned DMA transfers and NCCL collectives.

HUGEPAGES_2MB_COUNT="${HUGEPAGES_2MB_COUNT:-2048}" # 4 GiB default (2048 * 2 MiB)
DRY_RUN="${DRY_RUN:-false}"

log() {
  echo "[node-tune] $*"
}

if [ "$DRY_RUN" = "true" ]; then
  log "DRY_RUN=true: Printing target kernel configuration commands without modifying host state."
  echo "  1. CPU governor -> performance (/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)"
  echo "  2. THP enabled -> madvise (/sys/kernel/mm/transparent_hugepage/enabled)"
  echo "  3. THP defrag  -> defer+madvise (/sys/kernel/mm/transparent_hugepage/defrag)"
  echo "  4. Explicit 2MiB HugePages -> ${HUGEPAGES_2MB_COUNT} (/proc/sys/vm/nr_hugepages)"
  exit 0
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "[node-tune] ERROR: Run as root or pass DRY_RUN=true to inspect actions." >&2
  exit 1
fi

# 1. Lock CPU scaling governor to performance to avoid C-state / P-state wake latency on CUDA kernel launches
if ls /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1; then
  for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo "performance" >"$gov"
  done
  log "Set CPU scaling governor to performance."
else
  log "WARN: cpufreq sysfs interface unavailable (virtualized or container environment)."
fi

# 2. Configure Transparent Huge Pages to madvise (prevents khugepaged compaction jitter while allowing explicit opt-in)
if [ -f /sys/kernel/mm/transparent_hugepage/enabled ]; then
  echo "madvise" >/sys/kernel/mm/transparent_hugepage/enabled
  echo "defer+madvise" >/sys/kernel/mm/transparent_hugepage/defrag
  log "Configured THP mode=madvise defrag=defer+madvise."
fi

# 3. Allocate explicit 2MiB HugePages for DPDK/RDMA and pinned host buffers
sysctl -w "vm.nr_hugepages=${HUGEPAGES_2MB_COUNT}"
log "Allocated ${HUGEPAGES_2MB_COUNT} x 2MiB HugePages."

# 4. Apply sysctl tuning file if present
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYSCTL_CONF="${SCRIPT_DIR}/../sysctl/99-ai-gpu-node.conf"
if [ -f "$SYSCTL_CONF" ]; then
  sysctl -p "$SYSCTL_CONF"
  log "Applied sysctl profile from ${SYSCTL_CONF}."
fi
