#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -mavx2 -mfma -ffp-contract=off -Wall -Wextra -o probe probe.c -lm
echo "vpdpbusd count: $(objdump -d probe | grep -c vpdpbusd || true)"
