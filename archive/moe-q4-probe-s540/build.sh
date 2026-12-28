#!/bin/bash
set -e
gcc -O3 -march=x86-64-v2 -ffp-contract=off -o probe probe.c -lm
objdump -d probe | grep -c vpdpbusd || true
