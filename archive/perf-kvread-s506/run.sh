#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -mavx512f -mf16c -ffp-contract=off -o kvread kvread.c -lm
for i in 1 2; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 1 ./kvread
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
