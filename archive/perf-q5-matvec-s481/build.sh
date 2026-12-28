#!/bin/bash
# s481 build: candidate + s437 base (read-only) + bench.
# -ffp-contract=off so the f32 epilogue cannot FMA-contract
# differently between the two TUs (exactness gate is memcmp).
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off \
    -I../kernels-q5k -I. \
    bench.c cand.c ../kernels-q5k/q5k.c -o bench_q5_matvec -lm
echo "built ./bench_q5_matvec"
echo "vpdpbusd count (must be 0, no VNNI): $(objdump -d bench_q5_matvec | grep -c vpdpbusd || true)"
echo "vpmaddubsw count: $(objdump -d bench_q5_matvec | grep -c vpmaddubsw || true)"
