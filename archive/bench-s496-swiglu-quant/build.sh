#!/bin/bash
# s496: build ship (unmodified shipped source) + dfact + dftmp to
# /tmp/s496 (binaries not committed). Expect exactly one known
# 'simplify' note per binary (attn_head_prefill_simd_f16).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s496}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for arm in ship dfact dftmp; do
  if [ "$arm" = ship ]; then
    SRC="$HERE/../engine-v19-kvauto/engine.rt"
  else
    SRC="$HERE/engine_${arm}.rt"
  fi
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_s496${arm}" \
    --output "$OUT/engine_${arm}" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_s496${arm}=${SRC},core,std,mapped" \
    2>&1 | tee -a "$HERE/build.log"
done
grep -c "simplify" "$HERE/build.log" || true
ls -l "$OUT"
sha256sum "$OUT"/engine_ship "$OUT"/engine_dfact "$OUT"/engine_dftmp \
  "$HERE/../engine-v19-kvauto/engine.rt" \
  "$HERE/engine_dfact.rt" "$HERE/engine_dftmp.rt" | tee -a "$HERE/build.log"
