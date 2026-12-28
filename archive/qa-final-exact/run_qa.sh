#!/bin/bash
set -u
cd ~/workspace/llm-rattle-tier0/qa-final-exact
BIN=~/workspace/llm-rattle-tier0/engine-v12/engine_v12
MODEL=~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
{
echo "date_ist=$(TZ=Asia/Jerusalem date -Is)"
echo "host=$(hostname) nproc=$(nproc) loadavg=$(cat /proc/loadavg)"
echo "bin=$BIN sha256=$(sha256sum $BIN | cut -d' ' -f1)"
echo "model=$MODEL sha256=$(sha256sum $MODEL | cut -d' ' -f1)"
echo "pinning=taskset -c 3 [VM t1] greedy temp=0 defaults prefill=repack chunk=auto128 attn=w (exact-order scalar dot + SIMD weighted-V, bit-identical path)"
} > run_meta.txt
run() {
  name="$1"; shift
  echo "=== $name : taskset -c 3 $BIN $MODEL $* --attn w" | tee -a commands.txt
  start=$(date +%s.%N)
  taskset -c 3 "$BIN" "$MODEL" "$@" --attn w > "$name.txt" 2> "$name.stderr.txt"; rc=$?
  end=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$end-$start:.3f}')")
  echo "wall_s=$wall exit=$rc" > "$name.time.txt"
  echo "$name exit=$rc wall_s=$wall loadavg=$(cat /proc/loadavg)" | tee -a commands.txt
  grep -E "^timing|^done|^prompt source|^v12" "$name.txt" || true
}
: > commands.txt
run q1_capital_emptythink --prompt "What is the capital of France?" --gen 32
run q2_potus_date --prompt "Who is the President of the United States (POTUS)?" --date 26-12-2026 --gen 64
run q3_js_ts_think --prompt "What is the difference between JavaScript and TypeScript?" --think --gen 512
run q4_date_date --prompt "What is today's date? Answer in dd-mm-yyyy format." --date 26-12-2026 --gen 32
run q5_sqrt_i_think --prompt "What is the square root of i (the imaginary unit)?" --think --gen 512
echo "ALL_DONE $(TZ=Asia/Jerusalem date -Is) loadavg=$(cat /proc/loadavg)"
