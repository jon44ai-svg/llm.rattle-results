#!/bin/bash
# s499: build s203 dump engine (source read-only from perf-real-kv/,
# binary + dumps land here, gitignored), dump real KV+Q on the s422
# prompts (~3000 B, ctx~1k), replay f16/f32 tail hybrids.
# Quality proxy only; wall time is not a bench claim. [VM t1]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
MODEL="${MODEL:-$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf}"
COMPILER="$HOME/workspace/openrattle-01736db1/rattle"
cd "$HERE"
grep MemAvailable /proc/meminfo
if [ ! -x engine_dumpkv ]; then
  (cd "$COMPILER" && build/rattle build --unproved -O3 \
    --threads 2 \
    --crate-name engine_dumpkv --output "$HERE/engine_dumpkv" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    engine_dumpkv="$ROOT/perf-real-kv/engine.rt,core,std,mapped") \
    > build.log 2>&1
  echo "build rc=$?" >> build.log
  grep -n "simplify" build.log || echo "no simplify notes in build.log"
fi
head -c "${PROMPT_BYTES:-3000}" "$ROOT/docs/FINDINGS-2026-12-27.md" \
  > prompt_prose.txt
{ sed -n '2400,2900p' "$ROOT/engine-v17/engine.rt" || true; } | \
  head -c "${PROMPT_BYTES:-3000}" > prompt_code.txt
for name in prose code; do
  if [ ! -s "kv_$name.bin" ]; then
    grep MemAvailable /proc/meminfo
    taskset -c 3 ./engine_dumpkv "$MODEL" --raw \
      --prompt "$(cat prompt_$name.txt)" --gen 17 \
      --dump-kv "$HERE/kv_$name.bin" > "run_$name.txt" 2>&1
  fi
  grep -E "dump_kv|timing|gen" "run_$name.txt" | head -5
done
{
  python3 replay_hybrid.py --bytes
  python3 replay_hybrid.py kv_prose.bin prose-findings
  python3 replay_hybrid.py kv_code.bin code-engine-v17
} | tee results.txt
