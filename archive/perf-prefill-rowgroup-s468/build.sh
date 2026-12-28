#!/bin/bash
# s468: build ship (verbatim) / g32 / g64 / g128 / gall to /tmp/s468.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
OUT="${OUT:-/tmp/s468}"
mkdir -p "$OUT"
cp "$REPO/engine-v19-kvauto/engine.rt" "$OUT/ship.rt"
python3 "$HERE/transform_rowgroup.py" 32 "$OUT/g32.rt"
python3 "$HERE/transform_rowgroup.py" 64 "$OUT/g64.rt"
python3 "$HERE/transform_rowgroup.py" 128 "$OUT/g128.rt"
python3 "$HERE/transform_rowgroup.py" 1000000 "$OUT/gall.rt"
for a in ship g32 g64 g128 gall; do
  echo "=== build $a $(date -Is)"
  start=$(date +%s)
  (cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_$a" \
    --output "$OUT/engine_$a" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_$a=$OUT/$a.rt,core,std,mapped") 2>&1 | tee "$OUT/build-$a.log"
  echo "build_${a}_s=$(( $(date +%s) - start ))"
  grep -c simplify "$OUT/build-$a.log" || true
  ls -l "$OUT/engine_$a"
done
