#!/bin/bash
# s578: build base (unmodified kvauto) + candidate to /tmp/s578.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s578}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" | tee "$HERE/build.log"
build_one() {
  local name="$1" rt="$2"
  ( cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$name" --output "$OUT/$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$name=$rt,core,std,mapped" ) 2>&1 | tee -a "$HERE/build.log"
}
build_one engine_s578base "$HERE/../engine-v19-kvauto/engine.rt"
build_one engine_s578cand "$HERE/engine.rt"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT"
sha256sum "$OUT/engine_s578base" "$OUT/engine_s578cand"
