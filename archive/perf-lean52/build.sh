#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=native -ffp-contract=off -o bench bench.c -lm
taskset -c 1 ./bench 64.39
