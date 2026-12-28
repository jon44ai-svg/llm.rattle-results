#!/bin/bash
# s505: build shipped kvauto (base) + s505 candidate (cand)
# fresh to /tmp/s505 (binaries not committed).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s505}"; mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/check.py" 2>&1 | tee "$HERE/check.txt"
BASE="$HERE/../engine-v19-kvauto/engine.rt"
CAND="$HERE/engine.rt"
cd "$ROOT"
for spec in "base:$BASE" "cand:$CAND"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name engine_s505$name --output "$OUT/engine_s505$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_s505$name="$src,core,std,mapped" \
    2>&1 | tee -a "$HERE/build.log"
done
grep -c "simplify" "$HERE/build.log" || true
ls -l "$OUT"
