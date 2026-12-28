#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -ffp-contract=off -fno-ipa-icf -Wall -Wextra -o repack repack.c
for i in 1 2; do
  echo "== run$i loadavg: $(cat /proc/loadavg) =="
  taskset -c 3 ./repack
  echo "== run$i done loadavg: $(cat /proc/loadavg) =="
done
