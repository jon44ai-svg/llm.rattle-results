# s555 phone wrapper (Termux zsh). Edit the paths, then:
#   zsh run.zsh            plan only (spawns nothing, writes nothing)
#   zsh run.zsh verify     Paris + gen_sha identity gate, ~30 s
#   zsh run.zsh go1        1 round smoke, read the ETA heartbeat
#   zsh run.zsh go         3 rounds paired E vs ggml, resumes done arms
#   zsh run.zsh summary    re-summarize existing results, runs nothing
# Keep Termux foreground, phone plugged in, screen on, no parallel
# build/bench. Send back: $OUT/results.jsonl + summary.txt + meta.json
# Paths must be in Termux home, NOT /sdcard (noexec). No /tmp, no
# shebang execution. ggml is CPU-only (-ngl 0) inside the harness.

ENGINE="$HOME/s555/engine"                       # aarch64 engine (s179)
LLAMA_BENCH="$HOME/llama.cpp/build/bin/llama-bench"
MODEL="$HOME/models/Qwen3-0.6B-Q4_K_M.gguf"      # exact case matters
IDS="$HOME/s555/ids_pp128.txt"
OUT="$HOME/s555-out"
HERE="${0:A:h}"

run() {
  python3 "$HERE/bench_harness.py" "$1" --engine "$ENGINE" \
    --llama-bench "$LLAMA_BENCH" --model "$MODEL" \
    --ids-file "$IDS" --outdir "$OUT" --rounds "$2" --label phone
}
case "${1:-plan}" in
  plan)    run plan 3 ;;
  verify)  run verify 1 ;;
  go1)     run go 1 ;;
  go)      run go 3 ;;
  summary) run summary 3 ;;
  *) echo "usage: zsh run.zsh [plan|verify|go1|go|summary]"; exit 2 ;;
esac
