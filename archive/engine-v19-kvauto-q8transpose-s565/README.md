# engine-v19-kvauto-q8transpose-s565 — q8 tiled transpose candidate (s565)

Disjoint candidate: shipped `engine-v19-kvauto` untouched.
Only change (anchor-asserted `transform.py` from shipped
`engine.rt`): `quantize_repack` scatter form. Shipped quantizes
one token-block into tmp Q8K then scalar-scatters 256 qs +
16 bsums + d at stride `t_count`. Candidate processes a
32-token tile per block-column: quantize each token-block
(same `quantize_block`, pad lanes zero) into flat tile buffers
(qs[32*256], bsums[32*16], d[32]), then transpose-writes
contiguous 32-lane runs into ActsT. Same values, same ActsT
layout, no numerics/order change in any kernel. Banner
`v19-kvauto-q8transpose-s565`. Not shipped; promotion is
Jon's call. Basis: s467 C probe D/A 0.731 exact
(`perf-q8reuse-s467/`), DEAD-ENDS #27 (direct strided E dead,
tiled D surviving). `need_bsums` (s467 F) deliberately NOT
bundled — single-variable attribution.

## Hypotheses

Written before any build/run of this candidate (rule 12).
Bench: `bench-s565-q8transpose/`, paired AB/BA interleaved
vs shipped built from same tree, pp128/gen128
`--prefill orig-drop --chunk 64`, taskset [VM t1].

- H1 identity [VM t1]: candidate gen_sha == shipped ==
  `6f9867799d6f`, Paris true. Why: transpose writes the same
  qs/bsums/d values to the same ActsT slots; quantize_block
  unchanged.
- H2 prefill [VM t1]: paired pp candidate/shipped
  1.003-1.012. Why: s467 D cuts quantize_repack ~27% in C
  form; quant_repack is ~2.7-3.5% of prefill tok, ceiling
  ~0.7-0.9%. Range widened up for faster engine SIMD quant
  core (scatter share larger) and down for the extra flat-
  buffer copy this Rattle form needs (no [Q8K; 32] stack
  array; tmp Q8K copied contiguously into tile buffers).
- H3 decode [VM t1]: paired decode 0.995-1.005. Why:
  quantize_repack is prefill-only; decode path untouched.
  A decode move outside this = noise/contention, not signal.
- H4 build [VM t1]: unproved -O3 builds, exactly one known
  simplify note (`attn_head_prefill_simd_f16`, as shipped).
- H5 gate: candidate is promotion-worthy only if H1 exact
  AND paired pp >= 1.003 with A/A-style spread smaller than
  the gain; pp in 1.000-1.003 = inconclusive/park for quiet
  re-bench; pp < 1.000 = Rattle form fails (copy/codegen),
  close with that finding. Load is high tonight (other
  waves), so paired ratios only, absolutes not quotable.

## Hypotheses checked

Bench `bench-s565-q8transpose/` [VM t1, taskset -c 1 after
core-3 collision found; gen32 not gen128 in paired rounds,
deviation from Hypotheses bench line, identity pin run
separately at gen128]. Overnight contention: load1 2.3-15.8,
6+ concurrent engines, repeated OOM kills (rc=-9) of paired
runs despite load gate <5 + retries; absolutes ~3-10x below
quiet (pp 12.9-20.9 vs ~66 quiet) and not quotable.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 identity | gen_sha `6f9867799d6f`, Paris | candidate pp128/gen128 gen_sha **`6f9867799d6f`** (pin exact); Paris true both; pp128/gen32 both `ff4a1374eb22`; pad97 (n=97, pad lanes) both `26fcebf6b3dc` | **held** — exact incl. pad path |
| H2 pp 1.003-1.012 paired | 2 complete pairs only before bench stopped: r1 cand/shipped pp 20.95/16.65=1.258, r2 13.21/15.56=0.849; spread >> effect | **inconclusive** — contention noise ~±25% vs 0.7% ceiling; no speed claim |
| H3 decode 0.995-1.005 | paired tg r1 0.911, r2 1.727 | inconclusive, same noise; decode path untouched by construction |
| H4 build, 1 simplify | built 874,672 B, exactly one simplify note (`attn_head_prefill_simd_f16`) | held |
| H5 gate | exact + pp>=1.003 to promote | exact held, pp unresolved => **parked quiet gate**: candidate ready, promotion needs quiet paired pp128 (load<1.5, 5+ rounds AB/BA) — Jon's call, not shipped |

What it changes: Rattle form of s467 D exists and is
bit-exact; the only open question is whether the flat-buffer
copy eats the C-probe 27% quantize_repack gain. Quiet rerun
is one command: build both (candidate `build.sh`, shipped
from `engine-v19-kvauto/engine.rt`), `bench-s565-q8transpose/run.py`
(load gate already in harness). Bundle `need_bsums` (s467 F,
~0.14% prefill) only after transpose gain is measured, to
keep attribution clean.
