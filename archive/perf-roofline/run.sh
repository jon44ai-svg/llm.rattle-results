#!/bin/bash
# s118 roofline runner: build, then t1 pinned cpu3 (same CPU as bench-fair5)
# and t2 pinned cpu1,cpu3. cpu1/cpu3 is deliberate: sysfs shared_cpu_list
# shows L1/L2 shared by pairs (0-1) and (2-3), L3 shared by 0-3, so
# cpu1+cpu3 are the two distinct L1/L2 domains; cpu2+cpu3 would share L1/L2.
# Raw output lands in results-t1.txt / results-t2.txt next to this script.
set -euo pipefail
cd "$(dirname "$0")"

# -fno-tree-loop-distribute-patterns: otherwise gcc turns the copy loop
# into a memcpy call, and copy would measure glibc, not a plain vector loop
# like the other three kernels.
gcc -O3 -march=native -fno-tree-loop-distribute-patterns \
    -Wall -Wextra -o roofline roofline.c -pthread

{
    echo "date: $(date -Is)"
    echo "host: $(uname -srm)"
    echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "cpu quota (cgroup cpu.max): $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)"
    lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|L1d|L1i|L2|L3)' || true
} > env.txt
cat env.txt

echo "=== [VM t1] taskset -c 3 ./roofline 1 ==="
taskset -c 3 ./roofline 1 | tee results-t1.txt
echo "=== [VM t2] taskset -c 1,3 ./roofline 2 ==="
taskset -c 1,3 ./roofline 2 | tee results-t2.txt
