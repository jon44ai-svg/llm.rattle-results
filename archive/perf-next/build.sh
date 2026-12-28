#!/bin/bash
# Unproved build, Tier-0 pattern (same as ../perf-prefill3/build.sh,
# --threads 1 to stay light next to the parallel fair bench).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-next"
python3 "$HERE/transform.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 1 \
  --crate-name perf_next --output "$HERE/perf_next" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_next="$HERE/perf_next.rt,core,std"
