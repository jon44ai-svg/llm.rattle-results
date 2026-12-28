#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-run1.txt}"
gcc -O3 -mavx2 -Wall -Wextra -o "$HERE/probe" "$HERE/probe.c"
if objdump -d "$HERE/probe" | grep -Eq 'vpdpbusd|vpmaddubsw|zmm'; then
  echo "FAIL: VNNI/maddubs/zmm present"; exit 1
fi
echo "disasm: no vpdpbusd/vpmaddubsw/zmm"
echo "vpmaddwd count: $(objdump -d "$HERE/probe" | grep -c vpmaddwd)  vpmulld count: $(objdump -d "$HERE/probe" | grep -c vpmulld)"
uptime
taskset -c 3 "$HERE/probe" | tee "$HERE/$OUT"
python3 "$HERE/summary.py" "$HERE/$OUT" | tee "$HERE/summary-$OUT"
