#!/bin/bash
# Unproved build, same recipe as engine-v18-kvf16/build.sh.
# Expect the same single simplify note as s149
# (attn_head_prefill_simd group!=2 fallback); --score adds none.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_kvf16ppl --output "$HERE/engine_kvf16ppl" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_kvf16ppl="$HERE/engine.rt,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
echo "build rc=${PIPESTATUS[0]}" | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$HERE/engine_kvf16ppl"
