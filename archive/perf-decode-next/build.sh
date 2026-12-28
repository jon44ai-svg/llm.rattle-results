#!/bin/bash
# Unproved build, Tier-0 pattern (same as ../perf-decode2/build.sh).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-decode-next"
python3 "$HERE/gen_body.py"
python3 "$HERE/transform.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name perf_decode_next --output "$HERE/perf_decode_next" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_decode_next="$HERE/perf_decode_next.rt,core,std" \
  2>&1 | tee "$HERE/build.log"
echo "build rc=${PIPESTATUS[0]}" | tee -a "$HERE/build.log"
