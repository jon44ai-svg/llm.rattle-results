#!/bin/bash
# s502 micro build+run [VM t1]; OUT under /tmp (disjoint, no shipped dirs)
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s502}"
mkdir -p "$OUT"
python3 "$HERE/gen.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 1 \
  --crate-name attn_qreg_s502 --output "$OUT/attn_qreg" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  attn_qreg_s502="$HERE/attn_qreg.rt,core,std" \
  2>&1 | tee -a "$HERE/build.log"
uptime | tee "$HERE/${RUNFILE:-run1.txt}"
taskset -c 3 "$OUT/attn_qreg" 2>&1 | tee -a "$HERE/${RUNFILE:-run1.txt}"
uptime | tee -a "$HERE/${RUNFILE:-run1.txt}"
