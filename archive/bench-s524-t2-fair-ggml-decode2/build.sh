#!/bin/bash
# s524: build S/D/T from committed engine.rt as-is (no transform
# re-run, nothing outside this dir + /tmp/s524 written).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT=/tmp/s524; mkdir -p "$OUT"
build_one() { # crate engine_dir
  ( cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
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
    "$1=$REPO/$2/engine.rt,core,std,mapped" )
}
{
  sha256sum "$REPO/engine-v19-kvauto/engine.rt" \
            "$REPO/engine-v19-kvauto-decode2/engine.rt" \
            "$REPO/engine-v19-kvauto-threaded/engine.rt"
  build_one engine_v19kvauto engine-v19-kvauto
  build_one engine_decode2 engine-v19-kvauto-decode2
  build_one engine_v19kvautothreaded engine-v19-kvauto-threaded
  ls -l "$OUT"; sha256sum "$OUT"/*
} 2>&1 | tee "$(dirname "$0")/build.log"
grep -c simplify "$(dirname "$0")/build.log" || true
