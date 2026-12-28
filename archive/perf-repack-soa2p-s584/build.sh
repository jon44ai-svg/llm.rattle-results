#!/bin/bash
# s584: build candidate (soa2p) + baseline (decode2) unproved
# to /tmp/s584 (not committed). Same flags both arms.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s584}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for arm in cand base; do
  if [ "$arm" = cand ]; then SRC="$HERE/engine.rt"; else SRC="$HERE/../engine-v19-kvauto-decode2/engine.rt"; fi
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_s584_$arm" \
    --output "$OUT/engine_$arm" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_s584_$arm=$SRC,core,std,mapped" \
    2>&1 | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$OUT"
