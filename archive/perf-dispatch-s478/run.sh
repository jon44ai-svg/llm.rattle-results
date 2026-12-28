#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fno-ipa-icf -o dispatch dispatch.c
for i in 1 2; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 3 ./dispatch
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
