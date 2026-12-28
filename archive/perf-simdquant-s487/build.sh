#!/bin/bash
# s487: AVX2-only quantize variants. -march=x86-64-v3 = AVX2+FMA baseline
# (also Jon's 3450U); no VNNI/AVX-512 codegen. ffp-contract=off keeps
# iscale*x a single IEEE mul, identical across variants.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -ffp-contract=off -Wall -Wextra -o bench bench.c -lm
