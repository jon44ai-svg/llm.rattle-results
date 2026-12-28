#!/bin/bash
# s464 build: A ship (unmodified) + B kvouter + C bq2 -> /tmp/s464
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s464}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for spec in "engine_ship:$HERE/../engine-v19-kvauto/engine.rt" \
            "engine_kvouter:$HERE/engine_kvouter.rt" \
            "engine_bq2:$HERE/engine_bq2.rt"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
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
    "$name=$src,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$OUT"; sha256sum "$OUT"/engine_ship "$OUT"/engine_kvouter "$OUT"/engine_bq2
