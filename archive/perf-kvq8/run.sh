#!/bin/sh
# s150 KV Q8 bench. Usage: ./run.sh [outfile]
set -eu
cd "$(dirname "$0")"
cc -O3 -march=native -fno-math-errno -o kvq8 kvq8.c -lm
out="${1:-results.txt}"
{
  echo "date $(date -Is) host $(hostname) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  grep -m1 'model name' /proc/cpuinfo
  echo "taskset -c 3 [VM t1]"
  taskset -c 3 ./kvq8
} | tee "$out"
