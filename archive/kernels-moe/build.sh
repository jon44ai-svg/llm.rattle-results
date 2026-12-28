#!/bin/bash
# s113 MoE probe build. -ffp-contract=off is load-bearing: dequant
# must stay bit-identical to gguf-py (no FMA contraction). No VNNI.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off \
    -o moe_probe bench_moe.c moe.c -lm
echo "built ./moe_probe"
