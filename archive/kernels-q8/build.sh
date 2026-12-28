#!/bin/bash
# s438 Q8_0 probe build. -ffp-contract=off is load-bearing: dequant must
# stay bit-identical to gguf-py (no FMA contraction). AVX2 code is behind
# a per-function target attribute + runtime dispatch; the binary itself
# is generic x86-64. No VNNI.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off \
    -o q8_probe bench_q8.c q8.c -lm
echo "built ./q8_probe"
