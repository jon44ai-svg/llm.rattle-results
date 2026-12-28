#!/bin/bash
# s118 roofline runner: build, then t1/t2 pinned runs.
# Pin selection is topology-aware (s692):
# - If cpus 1 and 3 are in the affinity mask (the VM), behaviour is exactly
#   as before: t1 pinned cpu3 (same CPU as bench-fair5), t2 pinned cpu1,cpu3.
#   cpu1/cpu3 is deliberate there: sysfs shared_cpu_list shows L1/L2 shared
#   by pairs (0-1) and (2-3), L3 shared by 0-3, so cpu1+cpu3 are the two
#   distinct L1/L2 domains; cpu2+cpu3 would share L1/L2.
# - Otherwise (e.g. Colab free CPU: 2 vCPUs 0-1, one core + SMT) pins are
#   derived from the affinity mask: t1 = first available cpu, t2 = first
#   two available. Never fails on a missing cpu.
# Machine label: BENCH_LABEL env (e.g. "[Colab]") wins; default is [VM]
# only when the VM pins are used, else [local]. t2 on non-VM topology may
# land on SMT siblings, not distinct cores — the run says so, and such
# numbers are not comparable to [VM t2].
# Raw output lands in results-t1.txt / results-t2.txt next to this script.
set -euo pipefail
cd "$(dirname "$0")"

# -fno-tree-loop-distribute-patterns: otherwise gcc turns the copy loop
# into a memcpy call, and copy would measure glibc, not a plain vector loop
# like the other three kernels.
gcc -O3 -march=native -fno-tree-loop-distribute-patterns \
    -Wall -Wextra -o roofline roofline.c -pthread

# Available cpus from the affinity mask, space-separated, sorted.
CPUS=$(python3 -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))' 2>/dev/null \
    || seq 0 $(( $(nproc) - 1 )) | tr '\n' ' ')
# shellcheck disable=SC2086
set -- $CPUS
FIRST=${1:-0}
SECOND=${2:-$FIRST}

if printf '%s\n' "$@" | grep -qx 1 && printf '%s\n' "$@" | grep -qx 3; then
    T1_PIN=3
    T2_PIN=1,3
    LABEL=${BENCH_LABEL:-[VM]}
    TOPOLOGY="VM pins (cpu3; cpu1,3 distinct L1/L2 domains)"
else
    T1_PIN=$FIRST
    T2_PIN=$FIRST,$SECOND
    LABEL=${BENCH_LABEL:-[local]}
    TOPOLOGY="affinity-derived pins from cpus [$CPUS]; t2 may be SMT siblings, not distinct cores — not comparable to [VM t2]"
fi

{
    echo "date: $(date -Is)"
    echo "host: $(uname -srm)"
    echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "cpu quota (cgroup cpu.max): $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)"
    echo "affinity cpus: $CPUS"
    echo "label: $LABEL"
    echo "topology: $TOPOLOGY"
    lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|L1d|L1i|L2|L3)' || true
} > env.txt
cat env.txt

# LABEL is like "[Colab]"; strip brackets to form "[Colab t1]".
LABEL_NAME=${LABEL#[}
LABEL_NAME=${LABEL_NAME%]}
echo "=== [$LABEL_NAME t1] taskset -c $T1_PIN ./roofline 1 ==="
taskset -c "$T1_PIN" ./roofline 1 | tee results-t1.txt
echo "=== [$LABEL_NAME t2] taskset -c $T2_PIN ./roofline 2 ==="
taskset -c "$T2_PIN" ./roofline 2 | tee results-t2.txt
