#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -mavx2 -o argmax argmax.c -lm
for i in 1 2; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 3 ./argmax
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
