#!/bin/bash
# s495: build ship (shipped verbatim) / pair / pairj to /tmp/s495.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
OUT="${OUT:-/tmp/s495}"
mkdir -p "$OUT"
cp "$REPO/engine-v19-kvauto/engine.rt" "$OUT/ship.rt"
python3 "$HERE/transform.py" pair "$OUT/pair.rt"
python3 "$HERE/transform.py" pairj "$OUT/pairj.rt"
for name in ship pair pairj; do
  echo "=== build $name $(date -Is)"
  start=$(date +%s)
  (cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_$name" \
    --output "$OUT/engine_$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_$name=$OUT/$name.rt,core,std,mapped") 2>&1 | tee "$OUT/build-$name.log"
  echo "build_${name}_s=$(( $(date +%s) - start ))"
  grep -n simplify "$OUT/build-$name.log" || echo "no simplify notes $name"
  ls -l "$OUT/engine_$name"
done
sha256sum "$OUT"/engine_ship "$OUT"/engine_pair "$OUT"/engine_pairj
