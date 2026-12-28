#!/bin/bash
# s494 probe: exactness first (exit 1 on any mismatch), then timing.
set -e
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -mavx512f -ffp-contract=off -Wall -Wextra \
    -o probe probe.c -lm
uptime
taskset -c 3 ./probe
