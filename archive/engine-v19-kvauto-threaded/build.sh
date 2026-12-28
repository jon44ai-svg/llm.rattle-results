#!/bin/bash
# engine-v19-kvauto-threaded unproved build (s447):
# transform + candidate binary to /tmp/s447 (not committed).
# Expect exactly one 'simplify' note (attn_head_prefill_simd_f16,
# same as kvauto base).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s447}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_v19kvautothreaded \
  --output "$OUT/engine_v19kvautothreaded" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_v19kvautothreaded="$HERE/engine.rt,core,std,mapped" \
  2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$OUT"
