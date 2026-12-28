#!/bin/bash
# Unproved builds (engine-v17/build.sh recipe, paths local):
# v17 baseline from ../engine-v17/engine.rt + v18 simdquant from
# transform.py. Gate: ZERO `simplify` notes in build.log.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
for spec in "engine_v17 $HERE/../engine-v17/engine.rt" \
            "engine_v18simdquant $HERE/engine.rt" \
            "micro $HERE/micro.rt"; do
  set -- $spec
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$1" --output "$HERE/$1" \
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
  echo "build $1 rc=${PIPESTATUS[0]}" | tee -a "$HERE/build.log"
done
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$HERE/engine_v17" "$HERE/engine_v18simdquant" "$HERE/micro"
