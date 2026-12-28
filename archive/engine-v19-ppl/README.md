# engine-v19-ppl (s224)

engine-v19-topk + s83 `--score` teacher-forced NLL, stacked by
`transform.py` (ten anchor substitutions extracted from
engine-v18-ppl, extraction inlined as in perf-kvf16-gate) plus the s192
interaction fix: fused argmax (s153) skips the logits store
`--score` needs, so it is disabled under `--score` like `--debug`.

Purpose: prove the v19 promotion candidate scores **exactly**
like v17, closing the perplexity leg of the adoption gate
(s194) without relying on generation identity alone.

## Gates [VM t1] — `check.py`, `gates.txt`

- Build unproved -O3 pinned compiler, zero `simplify` notes.
- Gettysburg `--score`: all 315 per-token `score` lines and the
  summary byte-identical to v17 (`bench-perplexity/result.txt`):
  `tokens_scored=315 mean_nll=3.145201 ppl=23.2243 top1=129/315`.
- Without `--score`: pp128/gen128 gen_sha `6f9867799d6f`.

Exactness is expected — all five v19-topk stages are
bit-identical vs v17 — and now verified through the full-vocab
logsumexp path, which generation checks do not exercise.
