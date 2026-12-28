#!/bin/sh
set -e
cd "$(dirname "$0")"
python3 gen_sizes.py
gcc -O3 -march=x86-64-v3 -o arena_bench arena_bench.c
