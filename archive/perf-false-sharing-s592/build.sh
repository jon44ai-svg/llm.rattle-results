#!/bin/bash
# s592: build patched + unpatched threaded candidate copies.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
for mode in patched unpatched; do
  OUT="/tmp/kl-fs-592-$mode"; mkdir -p "$OUT"
  python3 "$HERE/transform.py" "$mode"
  cd "$ROOT"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name engine_v19kvautothreaded \
    --output "$OUT/engine_threaded" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_v19kvautothreaded="$HERE/engine_$mode.rt,core,std,mapped" \
    > "$HERE/build_$mode.log" 2>&1
  echo "$mode built $(ls -l "$OUT/engine_threaded" | awk '{print $5}') simplify=$(grep -c simplify "$HERE/build_$mode.log" || true)"
done
