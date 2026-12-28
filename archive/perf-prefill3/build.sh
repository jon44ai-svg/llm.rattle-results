#!/bin/bash
# Unproved build, Tier-0 pattern (same as ../perf-prefill2/build.sh).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-prefill3"
python3 "$HERE/transform.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name perf_prefill3 --output "$HERE/perf_prefill3" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_prefill3="$HERE/perf_prefill3.rt,core,std"
