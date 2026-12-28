# engine-v18-ppl — engine-v17 + `--score` teacher-forced NLL (s83)

**Gap:** engine-v17 has no scoring mode. `--debug` prints masked
top-5 logits only — no logsumexp, and the true next token is
usually outside the top-5 — so perplexity cannot be computed
from its output (kanban s83 note, released by claude).

**Patch** (`transform.py`, anchor-asserted from
`../engine-v17/engine.rt`, 6,488 lines, sha256 `5bd38d58…db6b`;
unproved build, zero `simplify` notes, binary 747,768 B):
`--score` forces gen_count=1, disables batched prefill
(per-token decode loop for every prompt position), computes
logits at every position, and after the existing wout matvec
accumulates full-vocab **unmasked** logsumexp (f32,
llama-perplexity-style) minus `logits[next prompt token]`.
Prints `score pos= tok= target= nll= top1=` per token and a
final `ppl tokens_scored= mean_nll= ppl= top1=` summary.
Generation path arithmetic untouched when `--score` absent.

**Gates [VM t1], 2026-12-27:** Paris default prompt text
identical ("The capital of France is **Paris**."); pp128
gen128 `--prefill orig-drop --chunk 64` gen ids + checksum
bit-identical vs the v17 binary (diff empty). Timings that run
were contention-hit (loadavg ~5–6, decode 3.35 tok/s) — not a
bench claim.

Usage: `engine_v18ppl <model.gguf> --raw --prompt "$(cat text)" --score`
(or `--ids CSV --score`). See `../bench-perplexity/`.
