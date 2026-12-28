#!/bin/bash
# Unproved build, Tier-0 pattern (perf-next build.sh), --threads 1.
# Compiler output teed to build.log for the simplify-refusal gate.
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/perf-repack-q6n8"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 1 \
  --crate-name perf_repack_q6n8 --output "$HERE/perf_repack_q6n8" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_repack_q6n8="$HERE/perf_repack_q6n8.rt,core,std" \
  2>&1 | tee -a "$HERE/build.log"
echo "build rc=0" | tee -a "$HERE/build.log"
echo "--- simplify notes (gate: none for rep_q6_* / matmat_rep_q6) ---"
grep -i "simplif" "$HERE/build.log" || echo "(none)"
