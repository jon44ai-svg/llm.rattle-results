#!/bin/bash
# s430 KL/top-20 harness [VM t1]: build engine_kl (kvauto +
# full-logits dump patch), tokenize alice with ggml, start
# llama-server b13368 -t 1, run harness.py, stop server.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf}"
LL="${LLAMA_DIR:-$HOME/workspace/llm-test-vm/llama-b13368/llama-b13368}"
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
export KL_PORT="${KL_PORT:-18099}"
cd "$HERE"
{ date -Is; uptime; sha256sum "$MODEL" \
    ../bench-perplexity/corpus/alice.txt; \
  "$LL/llama-server" --version; } > run_meta.log 2>&1 || true
python3 transform_kl.py | tee build.log
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_kl --output "$HERE/engine_kl" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_kl="$HERE/engine_kl.rt,core,std,mapped" \
  2>&1 | tee -a "$HERE/build.log"
grep -c simplify "$HERE/build.log" || echo "no simplify notes"
cd "$HERE"
taskset -c 3 "$LL/llama-tokenize" -m "$MODEL" \
  -f ../bench-perplexity/corpus/alice.txt --ids --no-bos \
  > ggml_ids.txt 2> tokenize.err
taskset -c 3 "$LL/llama-server" -m "$MODEL" -c 512 -t 1 \
  --port "$KL_PORT" --host 127.0.0.1 > server.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -s -m 2 "http://127.0.0.1:$KL_PORT/health" \
    | grep -q '"status":"ok"' && break
  sleep 1
done
curl -s "http://127.0.0.1:$KL_PORT/health"; echo
python3 harness.py 2>&1 | tee harness.log
uptime | tee -a run_meta.log
