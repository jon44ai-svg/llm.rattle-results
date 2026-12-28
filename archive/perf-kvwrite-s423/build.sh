#!/bin/bash
# s423: candidate + kvauto base ref to /tmp/s423 (not committed)
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s423}"; mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for spec in "cand:$HERE/engine.rt" "base:$HERE/../engine-v19-kvauto/engine.rt"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name engine_s423$name --output "$OUT/engine_s423$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_s423$name="$src,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT"
