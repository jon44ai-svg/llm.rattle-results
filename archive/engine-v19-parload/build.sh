#!/bin/bash
# Unproved build of v19-parload + fresh v19-topk and v17 refs;
# gate = ZERO simplify notes in build.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build_one() {
  local name="$1" src="$2" out="$3"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$name" --output "$HERE/$out" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$name=$src,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
  echo "build $out rc=${PIPESTATUS[0]}" | tee -a "$HERE/build.log"
}
build_one engine_v19parload "$HERE/engine.rt" engine_v19parload
build_one engine_v19topk "$HERE/../engine-v19-topk/engine.rt" engine_v19topk_ref
build_one engine_v17_ref "$HERE/../engine-v17/engine.rt" engine_v17_ref
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
ls -l "$HERE/engine_v19parload" "$HERE/engine_v19topk_ref" "$HERE/engine_v17_ref"
