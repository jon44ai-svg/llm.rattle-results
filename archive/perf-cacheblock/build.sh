#!/bin/bash
# s139 cache-blocking bench build. Generic x86-64 binary; the dot
# kernel carries target("avx2,avxvnni") (s133 dispatch winner).
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -Wall -Wextra -o cacheblock_bench cacheblock_bench.c
echo "built ./cacheblock_bench"
objdump -d cacheblock_bench | grep -m1 vpdpbusd || true
