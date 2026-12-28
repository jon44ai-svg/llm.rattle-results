#!/bin/bash
# s144 unproved build: v18-fusedgateup + v17 baseline from the
# same recipe/flags, so the paired bench differs only by the
# transform. Gate: ZERO `simplify` notes in build.log.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
build_one() { # $1=crate $2=engine.rt $3=output
  cd "$ROOT"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$1" --output "$3" \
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
}
build_one engine_v18fg "$HERE/engine.rt" "$HERE/engine_v18fg"
build_one engine_v17 "$HERE/../engine-v17/engine.rt" "$HERE/engine_v17_base"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
