#!/bin/bash
# s473: build shipped kvauto (base) + s423 kv_write f16
# candidate (cand) fresh to /tmp/s473 (binaries not committed).
# Sources read-only; sha256 asserted so the confirm is of
# exactly the s423 candidate vs exactly shipped.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s473}"; mkdir -p "$OUT"
BASE="$HERE/../engine-v19-kvauto/engine.rt"
CAND="$HERE/../perf-kvwrite-s423/engine.rt"
echo "544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4  $BASE" | sha256sum -c -
echo "18ba8c23064372800bcf89eeadd1464964203c3dad8902235d76302dfdae4ddc  $CAND" | sha256sum -c -
cd "$ROOT"
for spec in "base:$BASE" "cand:$CAND"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name engine_s473$name --output "$OUT/engine_s473$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_s473$name="$src,core,std,mapped"
done
ls -l "$OUT"
