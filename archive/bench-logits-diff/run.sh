#!/bin/bash
# s166 first-step top20 logits [VM t1]. Builds top20 variant of
# engine-v17 (unproved -O3, zero simplify gate), runs fixed raw
# prompts --gen 1 --debug, writes ours.txt. No llama binary on VM:
# see README for the blocked comparison procedure.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf}"
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
python3 "$HERE/transform_top20.py" | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_top20 --output "$HERE/engine_top20" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_top20="$HERE/engine_top20.rt,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
grep -n simplify "$HERE/build.log" && exit 1 || echo "no simplify notes"
{
sha256sum "$MODEL"
while IFS= read -r prompt; do
  echo "PROMPT: $prompt"
  taskset -c 3 "$HERE/engine_top20" "$MODEL" --raw \
    --prompt "$prompt" --gen 1 --debug 2>&1 \
    | grep -E "^(config|prompt_ids|top20|checksum) "
done < "$HERE/prompts.txt"
} | tee "$HERE/ours.txt"
