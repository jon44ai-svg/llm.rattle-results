#!/bin/bash
# s539 probe build. Links s113 kernels-moe/moe.c read-only.
# -ffp-contract=off matches s113 so expf/renormalise order is the
# shipped probe's; -mavx2 for the checked_simd scan only, no VNNI.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off -mavx2 \
    -o probe probe.c ../kernels-moe/moe.c -lm
echo "built ./probe"
