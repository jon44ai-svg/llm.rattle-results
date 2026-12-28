#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off \
  -I../kernels-q5k -I../perf-q5-matvec-s481 \
  integrate.c ../perf-q5-matvec-s481/cand.c ../kernels-q5k/q5k.c \
  -o bench_q5_integrate -lm
echo "built ./bench_q5_integrate"
echo "vpdpbusd count (must be 0, no VNNI): $(objdump -d bench_q5_integrate | grep -c vpdpbusd || true)"
echo "vpmaddubsw count: $(objdump -d bench_q5_integrate | grep -c vpmaddubsw || true)"
