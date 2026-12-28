#!/bin/bash
# s469 unproved Rattle probe build (Tier-0 pattern).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/gen_probe.py"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name perf_q6logits_slice_s469 --output "$HERE/probe" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  perf_q6logits_slice_s469="$HERE/probe.rt,core,std"
