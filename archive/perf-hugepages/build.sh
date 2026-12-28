#!/bin/sh
set -eu
cd "$(dirname "$0")"
gcc -O3 -march=native -Wall -Wextra -o hugepages_bench hugepages_bench.c
