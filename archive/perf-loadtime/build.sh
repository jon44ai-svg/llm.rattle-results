#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=native -Wall -Wextra -o loadtime_bench loadtime_bench.c -lpthread
echo "built ./loadtime_bench; run: ./loadtime_bench [model.gguf]  (workers self-pin cpus 3,1,2,0)"
