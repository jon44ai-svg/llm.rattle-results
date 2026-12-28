#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -ffp-contract=off -fno-ipa-icf -Wall -Wextra -o cacheblock cacheblock.c
echo "vpdpbusd count: $(objdump -d cacheblock | grep -c vpdpbusd || true)"
echo "zmm count: $(objdump -d cacheblock | grep -c zmm || true)"
for i in 1 2 3; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 3 ./cacheblock
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
