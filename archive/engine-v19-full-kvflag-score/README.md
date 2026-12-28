# engine-v19-full-kvflag-score (s247)

engine-v19-full-kvflag (s234 promotion-shaped candidate:
v19-topk + parload + P0 guards + runtime `--kv f32|f16`) with
s83 `--score` teacher-forced NLL stacked on top, closing the
adoption caveat that `--score` was not in the candidate dir.
Stacked by `transform.py`: ten anchor substitutions extracted
from engine-v18-ppl (as s224; two usage anchors adapted for
`[--kv f32|f16]`) onto the sha256-pinned
`engine-v19-full-kvflag/engine.rt`, plus the s192 interaction
fix (fused argmax disabled under `--score`, since it skips the
logits store scoring needs). `engine.rt` 7,803 lines, sha256
`b9a89141…0fef2`, deterministic; `tools/check_transforms.py`
22/22 incl. this dir.

## Gates [VM t1] — `check.py`, `gates.txt`

Identity gates are contention-proof (loadavg ~9.4 at start; no
speed claim).

- Build unproved -O3 pinned compiler, 867,512 B; exactly one
  `simplify` note, `attn_head_prefill_simd_f16` — the known
  s149/s192/s228/s234 note; f32 originals clean.
- Gettysburg `--score` default `--kv f32`: all 315 per-token
  `score` lines + summary byte-identical to v17
  (`bench-perplexity/result.txt`):
  `tokens_scored=315 mean_nll=3.145201 ppl=23.2243 top1=129/315`.
- Gettysburg `--score --kv f16`: all 315 lines + summary
  byte-identical to s188 kvf16 (`perf-kvf16-gate/ppl_kvf16.txt`):
  `mean_nll=3.088904 ppl=21.9530 top1=127/315` — flag path in
  the full stack is exactly the standalone kvf16 numerics
  through the full-vocab logsumexp path, not a drifted copy.
  (Lower ppl is not an improvement claim; s188/s204.)
- Without `--score`: pp128/gen128 gen_sha `6f9867799d6f`
  (f32) and `4a9dee8c4031` (f16), unchanged from s234.

Remaining promotion gates unchanged: quiet paired re-bench
both `--kv` modes, `kv16_load` inf/NaN, `--kv auto` threshold
(Jon's call), notebook rule-11 entry on promotion. Promotion
is Jon's call; this dir is the score-capable form of the
candidate, s234 remains the generation-only form.
