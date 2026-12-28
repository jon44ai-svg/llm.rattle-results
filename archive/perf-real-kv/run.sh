#!/bin/bash
# s203 real-KV replay: build dump engine, dump KV+Q on two long
# real prompts (prose = docs/FINDINGS head, code = engine-v17
# attention source), replay s150 variants. Dumps land here (gitignored)
# (hundreds of MB, not committed; /tmp is 512M tmpfs); metrics in results.txt.
# Contended VM: wall time is not a bench claim, quality only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
MODEL="${MODEL:-$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf}"
cd "$HERE"
./build.sh > build_run.log 2>&1
grep -c simplify build.log || true
head -c "${PROMPT_BYTES:-6000}" "$ROOT/docs/FINDINGS-2026-12-27.md" \
  > /tmp/prompt_prose.txt
sed -n '2400,2900p' "$ROOT/engine-v17/engine.rt" | head -c "${PROMPT_BYTES:-6000}" \
  > /tmp/prompt_code.txt
for name in prose code; do
  taskset -c 3 ./engine_dumpkv "$MODEL" --raw \
    --prompt "$(cat /tmp/prompt_$name.txt)" --gen 17 \
    --dump-kv $HERE/kv_$name.bin > run_$name.txt 2>&1
  grep -E "dump_kv|timing" run_$name.txt
done
{
  python3 replay.py kv_prose.bin prose-findings
  python3 replay.py kv_code.bin code-engine-v17
} | tee results.txt
