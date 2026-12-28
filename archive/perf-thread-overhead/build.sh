#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -pthread -o bench bench.c
