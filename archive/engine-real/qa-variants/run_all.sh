#!/bin/bash
set -u
cd ~/workspace/llm-rattle-tier0/engine-real/qa-variants
GGUF=~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
for name in "$@"; do
  ids=$(python3 -c "import json;print(','.join(map(str,json.load(open('prompts.json'))['$name']['ids'])))")
  gen=$(python3 -c "import json;print(json.load(open('prompts.json'))['$name']['gen'])")
  echo "=== $name gen=$gen start $(date -Is) ==="
  start=$(date +%s.%N)
  ../engine_real "$GGUF" "$ids" "$gen" > "run_${name}.txt" 2> "err_${name}.txt"; rc=$?
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.2f}')")
  echo "exit=$rc wall_s=$wall" | tee "time_${name}.txt"
  tail -n 5 "run_${name}.txt"; cat "err_${name}.txt"
  python3 ../decode.py "run_${name}.txt" > "decode_${name}.txt"
  grep -E "^(ids|text):" "decode_${name}.txt"
done
echo "ALL DONE $(date -Is)"
