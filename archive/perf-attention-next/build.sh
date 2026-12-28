#!/bin/bash
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-attention-next"
python3 "$HERE/gen.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 1 \
  --crate-name attn_next --output "$HERE/attn_next" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  attn_next="$HERE/attn_next.rt,core,std"
