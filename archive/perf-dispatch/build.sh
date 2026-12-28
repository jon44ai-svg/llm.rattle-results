#!/bin/bash
# Generic x86-64 baseline on purpose: per-kernel target attributes +
# runtime dispatch, so the same binary is the dispatch ladder demo.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64 -Wall -Wextra -o dispatch_bench dispatch_bench.c
echo "built ./dispatch_bench (gcc $(gcc -dumpversion), baseline x86-64)"
