#!/bin/bash
# Unproved build of the think-mask-patched engine-v12 (Tier-0 pattern,
# cf. ../engine-v12/build.sh). Writes only inside this dir.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/qa-thinkfix"
python3 "$HERE/transform.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_thinkfix --output "$HERE/engine_thinkfix" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_thinkfix="$HERE/engine.rt,core,std,mapped"
