#!/bin/bash
# Unproved build of a .rt file in this dir: build.sh <src.rt> <out>
# Same crate wiring as transformer-s0/build.sh (CI compiler checkout).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
SRC="$(readlink -f "$1")"; OUT="$(readlink -f "$2")"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name s1 --output "$OUT" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  s1="$SRC,core,std"
