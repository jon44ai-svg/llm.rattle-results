#!/bin/sh
set -eu
cd "$(dirname "$0")"
gcc -O3 -march=native -std=c11 -Wall -Wextra -o topk_bench topk_bench.c -lm
