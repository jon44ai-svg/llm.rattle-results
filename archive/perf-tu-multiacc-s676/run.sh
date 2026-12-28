#!/bin/sh
# Serial paired micro [VM t1]. Usage: sh run.sh [rounds]
set -eu
cd "$(dirname "$0")"
ROUNDS="${1:-201}"
export TMPDIR="$(mktemp -d "$(pwd)/.tmp.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT
gcc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra -o "$TMPDIR/tu_micro_$$" micro.c -lm
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "loadavg before: $(cut -d' ' -f1-3 /proc/loadavg)"
# load gate: wait bounded for loadavg1m<2, else paired-only label
i=0
while [ $i -lt 60 ]; do
  L=$(cut -d' ' -f1 /proc/loadavg)
  awk "BEGIN{exit !($L < 2)}" && break
  sleep 5; i=$((i+1))
done
echo "loadavg at start: $(cut -d' ' -f1-3 /proc/loadavg) (waited $((i*5))s)"
taskset -c 3 "$TMPDIR/tu_micro_$$" "$ROUNDS"
echo "loadavg after: $(cut -d' ' -f1-3 /proc/loadavg)"
