# s180 phone wrapper (Termux zsh). Edit the three paths, then:
#   zsh run.zsh        dry-run plan + topology (no bench)
#   zsh run.zsh probe  affinity probes only (cpuset check)
#   zsh run.zsh go1    1 round smoke
#   zsh run.zsh go     3 rounds, resumes finished arms
# Keep Termux foreground, phone plugged in, no parallel bench.
# Results: $OUT/results.jsonl + $OUT/summary.txt -> send both back.

ENGINE_BIN="$HOME/s180/engine_threaded"          # from s179 build
MODEL="$HOME/models/Qwen3-0.6B-Q4_K_M.gguf"
IDS_FILE="$HOME/s180/ids_pp128.txt"
LLAMA_BENCH=""                                    # optional ggml path
OUT="$HOME/s180-out"
HERE="${0:A:h}"

typeset -a extra
[[ -n "$LLAMA_BENCH" ]] && extra=(--llama-bench "$LLAMA_BENCH")

case "${1:-plan}" in
  plan)  python3 "$HERE/pin_bench.py" --dry-run "${extra[@]}" ;;
  probe) python3 "$HERE/pin_bench.py" --probe-only "${extra[@]}" ;;
  go1)   python3 "$HERE/pin_bench.py" --engine-bin "$ENGINE_BIN" \
           --model "$MODEL" --ids-file "$IDS_FILE" --outdir "$OUT" \
           --rounds 1 "${extra[@]}" ;;
  go)    python3 "$HERE/pin_bench.py" --engine-bin "$ENGINE_BIN" \
           --model "$MODEL" --ids-file "$IDS_FILE" --outdir "$OUT" \
           --rounds 3 "${extra[@]}" ;;
  *) echo "usage: zsh run.zsh [plan|probe|go1|go]"; exit 2 ;;
esac
