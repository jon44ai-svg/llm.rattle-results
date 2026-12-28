#!/bin/bash
# s460: build R in {1,2,4,8,16} sequentially, unproved -O3,
# same compiler/libs as engine-v19-kvauto/build.sh (no transform.py:
# gen.py already produced full sources in /tmp/s460).
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /tmp/s460
python3 "$HERE/gen.py" | tee "$HERE/gen.log"
for R in 1 2 4 8 16; do
  echo "=== build n$R $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  ( cd "$ROOT" && build/rattle build --unproved -O3 --threads 2 \
    --crate-name "engine_s460n$R" \
    --output "/tmp/s460/engine_n$R" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "engine_s460n$R=/tmp/s460/engine_n$R.rt,core,std,mapped" \
  ) > "$HERE/build_n$R.log" 2>&1
  echo "n$R rc=0 simplify: $(grep -c simplify "$HERE/build_n$R.log" || true)"
  grep simplify "$HERE/build_n$R.log" || true
  ls -l "/tmp/s460/engine_n$R"
done
echo "ALL BUILT $(date +%T)"
