# bench-s429-ggml-diff — shipped kvauto + v19 vs local ggml b13368: ppl/greedy diffs

s429 retry2 (Quill, branch `quill/s429`). Jon 2026-12-28 00:43/00:44 IST:
"build and run engine-v19-kvauto, engine-v19, and ggml for the bench";
00:45: hypotheses before/checked after (rule 12). **No download**:
ggml is the local official prebuilt b13368 already on this VM
(`~/workspace/tools/llama.cpp-prebuilt/`, tarball sha256 pinned in
`docs/LLAMA-RESTORE.md`), headers from the local b13368 tree.
Disjoint dir; no kanban/STATUS/shipped-engine edits.

Arms, all Qwen3-0.6B Q4_K_M (`ac2d9771…d524a`), raw prompts (no
ChatML/system/BOS), `taskset -c 3` [VM t1]:
- A = `engine-v19-kvauto` (shipped, default `--kv f32`; also `--kv f16`
  for the ppl leg), fresh build from committed `engine.rt`.
- B = `engine-v19`, fresh build from committed `engine.rt`.
  Note: plain v19 has **no `--score`** (grep count 0; kvauto has it),
  so B joins the greedy leg only; the ppl leg is A vs ggml, with B's
  ppl identity carried by greedy identity + `engine-v19-ppl` (s224).
- C = ggml b13368 via a raw-logit harness (`llref.cpp` here, linking
  local `libllama.so`; the s164 harness source was not committed, only
  its outputs, so this is a reimplementation to the same output
  format). Two configs: default (f16 KV, FA auto) and KV f32 + no FA.

Legs: (1) ppl — Gettysburg `../bench-perplexity/text.txt` stripped
(no trailing newline), 316 tokens / 315 scored, teacher-forced NLL
identical scoring set both sides (not llama-perplexity, s164 reason).
(2) greedy 128 — the 3 s165 raw prompts in
`../bench-llama-match/prompts.txt`, temp 0, compare gen id lists,
longest common prefix, first divergence. This is a correctness diff,
not a speed bench; wall times are not quoted as claims.

## Hypotheses

Written and committed before any s429 build/run [VM t1]:

- H1 identity A/B: A (default f32) and B greedy gen ids are identical
  to each other and to s165 `ours.json` on all 3 prompts (gen_sha
  `8e28786c020d` / `c766454f0178` / `f708b9b5fc16`), prompt ids equal
  s165 (5/6/14). Why: kvauto default f32 and v19 are both pinned
  bit-identical to v17 on pp128/gen128 (`6f9867799d6f`, bench-fair6).
- H2 ppl A [VM t1]: `--kv f32` ppl **23.2243** (mean_nll 3.145201,
  top1 129/315), score lines byte-identical to
  `../bench-perplexity/result.txt`; `--kv f16` ppl **21.9530**
  (top1 127/315). Why: s327/s351 kvauto corpus spot pinned exactly
  this; deterministic rerun.
- H3 ppl C [VM t1]: ggml default ppl **22.3630** (mean_nll 3.107408,
  top1 131/315), KV-f32/no-FA ppl **23.9428** (3.175666, 125/315),
  prompt ids identical to A's 316. Why: same b13368 zen4 backend,
  t1, same model/text as s164 VM rerun; deterministic.
- H4 ppl verdict [VM t1]: A f32 (23.2243) sits inside the ggml config
  spread [22.3630, 23.9428] (spread 1.58); per-token |Δnll| max
  2.41 (default) / 2.84 (f32), top-1 agreement 281/280 of 315 —
  numerics only, no misalignment (s164 gate).
- H5 greedy C [VM t1]: common prefix vs A/B — default 128/30/15,
  KV-f32 26/8/128 on prompts 0/1/2 (s165 table); prompt ids equal.
  Why: same deterministic ggml configs as s165 VM rerun.
- H6 build: A/B fresh builds unproved -O3 succeed; A exactly one
  known `simplify` note, B zero. ggml harness links local b13368
  with no download; tarball + model + text sha256 match pins.

## Hypotheses checked

Run 2026-12-28 02:28–02:32 IST [VM t1], `run.py` (builds A/B/llref
fresh, pins asserted, no download; ggml backend
`libggml-cpu-zen4.so` per `*.stderr.txt`). Loadavg 1m 1.81→2.10 —
correctness diff, no speed claim. Evidence: `results.json`,
`summary.txt`, raw `ppl_*.txt` / `greedy_*.txt`.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | A=B=s165 gen_sha 8e28786c/c766454f/f708b9b5, ids 5/6/14 | exact, all 3 prompts | held | shipped kvauto ≡ v19 greedy |
| H2 | A f32 ppl 23.2243 top1 129, f16 21.9530/127 | exact; f32 score+ppl lines byte-identical to s83 | held | ppl pin reproduced fresh |
| H3 | C default 22.3630/131, kvf32 23.9428/125, ids = A | exact both, ids equal (316) | held | local b13368 = s164 reference |
| H4 | A inside [22.3630,23.9428]; max\|Δnll\| 2.41/2.84; agree 281/280 | 23.2243 inside; 2.4135/2.8435; 281/315, 280/315 | held | numerics only, no misalignment |
| H5 | greedy prefix default 128/30/15, kvf32 26/8/128 | exact | held | splits at ggml top-2 gaps 0.043–0.198 (near-ties) |
| H6 | A 1 simplify, B 0, pins match, no download | A 870,336 B 1 note; B 755,808 B 0; pins ok | held | — |

First divergences (pos, ours→ggml, ggml top-2 gap): default p1
30: 279→1576 gap 0.198; p2 15: 19809→25385 gap 0.159. KV-f32 p0
26: 5429→8585 gap 0.088; p1 8: 3015→34684 gap 0.043. All near-tie
splits per s165 gate (gap ≲0.35), and the two ggml configs split
from each other on every prompt — config noise, not misalignment.
s429 gate met with local binary: the s164/s165 verdict now holds
for the shipped `engine-v19-kvauto` (and v19 greedy) built fresh,
not just v17/v18-era outputs. No promotion/kanban/STATUS change.
