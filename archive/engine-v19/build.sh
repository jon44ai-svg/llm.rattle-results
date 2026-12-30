#!/bin/bash
# engine-v19 unproved build + fresh v17 (paired bench/debug diff).
# Binaries to /tmp (not committed); gate = zero 'simplify' notes.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s184}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for spec in "engine_v19 $HERE/engine.rt" \
            "engine_v17 $HERE/../../engine-v17/engine.rt"; do
  set -- $spec
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$1" --output "$OUT/$1" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$1=$2,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$OUT"
