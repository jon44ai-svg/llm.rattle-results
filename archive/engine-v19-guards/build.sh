#!/bin/bash
# engine-v19-guards unproved build (s217): transform + guard
# tests + v19-guards/v17-ref/test_guards binaries to /tmp/s217
# (not committed). Gate = zero 'simplify' notes in build.log.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s217}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/test_guards.py" emit 2>&1 | tee -a "$HERE/build.log"
cd "$ROOT"
for spec in "engine_v19guards $HERE/engine.rt" \
            "engine_v17_ref $HERE/../engine-v17/engine.rt"; do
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
  --crate-name test_guards --output "$OUT/test_guards" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  test_guards="$HERE/test_guards.rt,core,std" 2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
python3 "$HERE/test_guards.py" 2>&1 | tee "$HERE/test_guards.txt"
ls -l "$OUT"
