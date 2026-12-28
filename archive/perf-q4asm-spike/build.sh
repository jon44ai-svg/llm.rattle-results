#!/bin/bash
# s121 spike build: unproved, same shape as engine-v17/build.sh and
# CI's q4k_asm build. Output to /tmp (not committed).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/tmp/s121/q4asm_spike}"
mkdir -p "$(dirname "$OUT")"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name q4asm_spike --output "$OUT" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  q4asm_spike="$HERE/src/main.rt,core,std"
echo "built $OUT"
echo "vpmaddubsw count in binary:"
objdump -d "$OUT" | grep -c vpmaddubsw || true
