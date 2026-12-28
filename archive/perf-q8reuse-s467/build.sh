#!/bin/bash
set -e
gcc -O3 -march=x86-64-v3 -o probe probe.c -lm
