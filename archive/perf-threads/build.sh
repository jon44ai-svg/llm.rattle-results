#!/bin/bash
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-threads"
cd "$ROOT"
time build/rattle build --unproved -O3 --threads 2 \
  --crate-name perf_threads --output "$HERE/probe" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_threads="$HERE/probe.rt,core,std"
