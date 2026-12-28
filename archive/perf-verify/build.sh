#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra -o verify_bench verify_bench.c -lm
echo built ./verify_bench
