#!/bin/bash
# Generic x86-64 baseline on purpose: per-kernel target attributes +
# runtime dispatch, same as perf-dispatch/build.sh.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64 -Wall -Wextra -o test_dispatch test_dispatch.c dispatch.c
echo "built ./test_dispatch (gcc $(gcc -dumpversion), baseline x86-64)"
