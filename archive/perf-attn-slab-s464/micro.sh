#!/bin/bash
# s464 micro build+run [VM t1]
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/gen_micro.py" 2>&1 | tee "$HERE/micro_build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 1 \
  --crate-name attn_micro_s464 --output /tmp/s464/attn_micro \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  attn_micro_s464="$HERE/attn_micro.rt,core,std" \
  2>&1 | tee -a "$HERE/micro_build.log"
uptime
taskset -c 3 /tmp/s464/attn_micro 2>&1 | tee "$HERE/micro_run.txt"
uptime
