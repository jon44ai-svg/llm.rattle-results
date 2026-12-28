#!/bin/bash
# s572: transform decode2+kvwrite -> engine.rt here, build
# shipped/decode2/bundle fresh to /tmp/s572 (not committed).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s572}"; mkdir -p "$OUT"
SHIP="$HERE/../engine-v19-kvauto/engine.rt"
DEC2="$HERE/../engine-v19-kvauto-decode2/engine.rt"
echo "544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4  $SHIP" | sha256sum -c -
echo "09b60057bb0a5ccd1f06749d2bc23724c5091af911a4c5970e1fc6c7f90b6fa2  $DEC2" | sha256sum -c -
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
sha256sum "$HERE/engine.rt" | tee -a "$HERE/build.log"
cd "$ROOT"
for spec in "shipped:$SHIP" "decode2:$DEC2" "bundle:$HERE/engine.rt"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name engine_s572$name --output "$OUT/engine_s572$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_s572$name="$src,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT"
