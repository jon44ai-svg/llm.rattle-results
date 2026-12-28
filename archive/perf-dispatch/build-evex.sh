#!/bin/bash
# Baseline x86-64 on purpose: per-rung target attributes, like build.sh.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O2 -march=x86-64 -Wall -Wextra -o evex_probe evex_probe.c
echo "built ./evex_probe (gcc $(gcc -dumpversion), baseline x86-64)"
