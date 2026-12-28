#!/bin/bash
# Unproved build (same pattern as ../engine-intdot/build.sh).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/engine-threaded"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_threaded --output "$HERE/engine_threaded" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_threaded="$HERE/engine.rt,core,std,mapped"
