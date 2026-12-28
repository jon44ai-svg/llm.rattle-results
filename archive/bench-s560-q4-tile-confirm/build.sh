#!/bin/bash
# s560: build n4 (shipped verbatim) / n8 / n16 to /tmp/s560.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
OUT="${OUT:-/tmp/s560}"
mkdir -p "$OUT"
cp "$REPO/engine-v19-kvauto/engine.rt" "$OUT/n4.rt"
python3 "$HERE/../perf-prefill-tile-s459/transform_tile.py" 8 "$OUT/n8.rt"
python3 "$HERE/../perf-prefill-tile-s459/transform_tile.py" 16 "$OUT/n16.rt"
for r in 4 8 16; do
  echo "=== build n$r $(date -Is)"
  start=$(date +%s)
  (cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_n$r" \
    --output "$OUT/engine_n$r" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_n$r=$OUT/n$r.rt,core,std,mapped") 2>&1 | tee "$OUT/build-n$r.log"
  echo "build_n${r}_s=$(( $(date +%s) - start ))"
  grep -c simplify "$OUT/build-n$r.log" || true
  ls -l "$OUT/engine_n$r"
done
