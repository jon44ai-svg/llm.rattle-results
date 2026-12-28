#!/bin/bash
# Generic x86-64 binary; SIMD paths behind target attributes +
# runtime dispatch in a real integration (perf-dispatch/DESIGN.md).
# Bench host must have avx2 + avx_vnni (verified [VM]: EPYC 9D25).
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -fno-fast-math -Wall -Wextra \
    -o q8quant_bench q8quant_bench.c
echo "built ./q8quant_bench"
objdump -d q8quant_bench | grep -c vpdpbusd | xargs echo "vpdpbusd instrs:"
