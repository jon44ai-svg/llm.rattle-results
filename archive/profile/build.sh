#!/bin/bash
# Unproved build of the profile-instrumented copy (cf. ../engine-repack/build.sh).
# NOTE: does NOT run copied transform.py (that regenerates engine.rt from
# ../engine-prefill); profile_transform.py derives engine_profile.rt from
# the copied engine.rt in this dir.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/profile"
python3 "$HERE/profile_transform.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_profile --output "$HERE/engine_profile" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_profile="$HERE/engine_profile.rt,core,std,mapped"
