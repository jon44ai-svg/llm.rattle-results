#!/bin/bash
# tokenizer-fix candidate unproved build (s456):
# transform of shipped engine-v19-kvauto + user_defined
# added-token parse; binary to /tmp/s456 (not committed).
# Expect exactly one 'simplify' note (attn_head_prefill_simd_f16,
# same as shipped).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s456}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_tokfix \
  --output "$OUT/engine_tokfix" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_tokfix="$HERE/engine.rt,core,std,mapped" \
  2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$OUT"
