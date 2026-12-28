#!/bin/bash
# engine-v19-full-kvflag-parload2 unproved build (s246):
# transform + guard tests + candidate/test_guards binaries to
# /tmp/s246 (not committed). Expect exactly one 'simplify' note
# (attn_head_prefill_simd_f16, same as s149/s228/s234).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s246}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/test_guards.py" emit 2>&1 | tee -a "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_v19fullkvflagparload2 \
  --output "$OUT/engine_v19fullkvflagparload2" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_v19fullkvflagparload2="$HERE/engine.rt,core,std,mapped" \
  2>&1 | tee -a "$HERE/build.log"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name test_guards --output "$OUT/test_guards" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  test_guards="$HERE/test_guards.rt,core,std" 2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
python3 "$HERE/test_guards.py" 2>&1 | tee "$HERE/test_guards.txt"
ls -l "$OUT"
