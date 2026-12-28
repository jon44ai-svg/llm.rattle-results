#!/bin/bash
# s130 prefetch sweep build. AVX2 kernel via target attribute.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -Wall -Wextra -o prefetch_bench prefetch_bench.c
echo "built ./prefetch_bench"
objdump -d prefetch_bench | grep -c prefetcht0 || true
objdump -d prefetch_bench | grep -c prefetchnta || true
