#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
gcc -O3 -march=x86-64 -std=c11 -Wall -Wextra -o "$HERE/bench" "$HERE/bench.c"
echo "vpdpbusd count: $(objdump -d "$HERE/bench" | grep -c vpdpbusd || true)"
echo "zmm count: $(objdump -d "$HERE/bench" | grep -c zmm || true)"
echo "intrinsic headers: $(grep -rc 'immintrin\|arm_neon' "$HERE"/*.h "$HERE"/*.c | grep -v ':0' || echo 0)"
