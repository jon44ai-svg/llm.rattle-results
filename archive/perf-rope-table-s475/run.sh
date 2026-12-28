#!/bin/bash
set -e
gcc -O3 -mavx512f -ffp-contract=off -fno-fast-math -o probe probe.c -lm
taskset -c 3 ./probe
