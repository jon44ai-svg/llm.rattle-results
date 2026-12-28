# s553 phone wrapper (Termux zsh). Edit the paths, then:
#   zsh run.zsh          plan only (spawns nothing, writes nothing)
#   zsh run.zsh check    preflight verdict, <10 s
#   zsh run.zsh neon     NEON oracle build+run, ~1 min, resumable
#   zsh run.zsh neon-force  redo NEON even if prior result exists
#   zsh run.zsh engine   refuse fast while engine is x86-only
# Keep Termux foreground, phone plugged in, no parallel bench/build.
# Send back: $OUT/summary.json + newest $OUT/preflight-*.log
# (+ $OUT/neon-result.txt if neon ran). Paths must be in Termux
# home, NOT /sdcard (noexec). No /tmp, no shebang execution.

MODEL="$HOME/models/Qwen3-0.6B-Q4_K_M.gguf"   # exact case matters
COMPILER="$HOME/s553/rattle"                  # copied rattle, if any
NEON_SRC="$HOME/s553/test_neon.c"             # + neon_kernel.h beside it
OUT="$HOME/s553-out"
HERE="${0:A:h}"

case "${1:-plan}" in
  plan|check|neon|engine)
    python3 "$HERE/preflight.py" "$1" --model "$MODEL" \
      --compiler "$COMPILER" --neon-src "$NEON_SRC" --outdir "$OUT" ;;
  neon-force)
    python3 "$HERE/preflight.py" neon --force --model "$MODEL" \
      --compiler "$COMPILER" --neon-src "$NEON_SRC" --outdir "$OUT" ;;
  *) echo "usage: zsh run.zsh [plan|check|neon|neon-force|engine]"; exit 2 ;;
esac
