#!/bin/bash
# engine-v18-i16fix unproved build, same shape as engine-v17.
# Binaries to /tmp (not committed); build.log gate = zero
# 'simplify' notes. Also builds v17 (paired bench/gen_sha) and
# the test_i16 regression binary.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s181}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/test_bound.py" 2>&1 | tee "$HERE/test_bound.txt"
cd "$ROOT"
for spec in "engine_v18_i16fix $HERE/engine.rt" \
            "engine_v17 $HERE/../engine-v17/engine.rt"; do
  set -- $spec
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$1" --output "$OUT/$1" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$1=$2,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
build/rattle build --unproved -O3 --threads 2 \
  --crate-name test_i16 --output "$OUT/test_i16" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  test_i16="$HERE/test_i16.rt,core,std" 2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
"$OUT/test_i16" | tee "$HERE/test_i16.txt"
ls -l "$OUT"
