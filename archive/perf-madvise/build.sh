#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=native -Wall -Wextra -o madvise_bench madvise_bench.c
echo "built ./madvise_bench; run: taskset -c 3 ./madvise_bench [model.gguf]"
