#!/bin/bash
# s570 fresh builds: A shipped, B q6-hoist-only. Binaries to /tmp, logs here.
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
python3 "$HERE/make_variant.py" | tee "$HERE/build.log"
build_one() { # name src outdir
  mkdir -p "$3"
  (cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$1" --output "$3/$1" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$1=$2,core,std,mapped") >>"$HERE/build.log" 2>&1
  ls -l "$3/$1" | tee -a "$HERE/build.log"
}
build_one engine_s570ship "$REPO/engine-v19-kvauto/engine.rt" /tmp/s570-ship
build_one engine_s570q6 "$HERE/engine_q6hoist.rt" /tmp/s570-q6
grep -c simplify "$HERE/build.log" || true
sha256sum /tmp/s570-ship/engine_s570ship /tmp/s570-q6/engine_s570q6 | tee -a "$HERE/build.log"
