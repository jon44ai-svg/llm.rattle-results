# s554 phone wrapper (Termux zsh). Edit the two paths, then:
#   zsh run.zsh        plan only (spawns nothing, writes nothing)
#   zsh run.zsh probe  preflight + affinity probes only (seconds)
#   zsh run.zsh go1    1 round smoke, 9 ggml arms (~1-2 min est.)
#   zsh run.zsh go     3 rounds, resumes finished arms (~4-6 min est.)
# Needs bench-s180-phone-pinning/ as a sibling dir (imported helpers).
# Keep Termux foreground, phone plugged in, no parallel bench/build.
# Results: $OUT/results.jsonl + $OUT/summary.txt -> send both back.

LLAMA_BENCH="$HOME/llama.cpp/build/bin/llama-bench"  # Jon's ggml build
MODEL="$HOME/models/Qwen3-0.6B-Q4_K_M.gguf"
OUT="$HOME/s554-out"
HERE="${0:A:h}"

# 7050 topology is auto-detected; uncomment if cpufreq sysfs unreadable:
# TOPO=(--big 6,7 --little 0-5)
typeset -a TOPO

case "${1:-plan}" in
  plan)  python3 "$HERE/pin_prep.py" --dry-run "${TOPO[@]}" ;;
  probe) python3 "$HERE/pin_prep.py" --probe-only \
           --llama-bench "$LLAMA_BENCH" --model "$MODEL" "${TOPO[@]}" ;;
  go1)   python3 "$HERE/pin_prep.py" --llama-bench "$LLAMA_BENCH" \
           --model "$MODEL" --outdir "$OUT" --rounds 1 "${TOPO[@]}" ;;
  go)    python3 "$HERE/pin_prep.py" --llama-bench "$LLAMA_BENCH" \
           --model "$MODEL" --outdir "$OUT" --rounds 3 "${TOPO[@]}" ;;
  *) echo "usage: zsh run.zsh [plan|probe|go1|go]"; exit 2 ;;
esac
