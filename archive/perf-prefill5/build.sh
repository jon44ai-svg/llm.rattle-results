#!/bin/bash
set -euo pipefail
gcc -O3 -march=native -o bench bench.c -lm
