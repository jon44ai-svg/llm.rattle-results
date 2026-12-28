#!/bin/sh
# Serial paired micro [VM t1]. Usage: sh run.sh [rounds]
set -eu
cd "$(dirname "$0")"
ROUNDS="${1:-201}"
export TMPDIR="$(mktemp -d "$(pwd)/.tmp.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT
gcc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra -o "$TMPDIR/tu_g4_$$" micro.c -lm
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "loadavg before: $(cut -d' ' -f1-3 /proc/loadavg)"
taskset -c 3 "$TMPDIR/tu_g4_$$" "$ROUNDS"
echo "loadavg after: $(cut -d' ' -f1-3 /proc/loadavg)"
