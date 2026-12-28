#!/bin/bash
# Generic x86-64 baseline; AVX2 only via per-function target attributes
# (no VNNI anywhere). -ffp-contract=off keeps epilogue order identical
# across variants so bit-identical memcmp is meaningful.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off -march=x86-64 \
    -o bench bench.c -lm
echo "built ./bench"
