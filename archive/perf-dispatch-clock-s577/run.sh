#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -mavx512f -mf16c -ffp-contract=off -o clock clock.c -lm
for i in 1 2 3; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 3 ./clock
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
