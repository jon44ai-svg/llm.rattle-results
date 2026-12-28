#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math \
   -Wall -Wextra -o touch touch.c -lm
echo "built ./touch"
# no zmm/VNNI check
if objdump -d touch | grep -E "zmm|vpdpbusd|vpopcnt" >/dev/null; then
  echo "FAIL: zmm/VNNI present"; exit 1
fi
echo "no zmm/VNNI ok"
