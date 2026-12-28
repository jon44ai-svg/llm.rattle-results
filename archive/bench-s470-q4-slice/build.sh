#!/bin/bash
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=/tmp/s470; mkdir -p "$OUT"
: > "$HERE/build.log"
for v in a_base b_slice_u4 c_slice_u8; do
  echo "== $v" | tee -a "$HERE/build.log"
  (cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "s470_$v" --output "$OUT/$v" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "s470_$v=$HERE/$v.rt,core,std,mapped") 2>&1 | tee -a "$HERE/build.log"
done
grep -n simplify "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT"
