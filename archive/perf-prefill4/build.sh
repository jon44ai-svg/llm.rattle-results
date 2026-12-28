#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -o bench bench.c
gcc -O3 -march=x86-64-v2 -o bench_epi bench_epi.c -lm
