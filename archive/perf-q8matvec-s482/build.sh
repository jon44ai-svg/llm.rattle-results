#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math -Wall -Wextra -o bench bench.c -lm
