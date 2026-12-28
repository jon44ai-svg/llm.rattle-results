# perf-kvwrite-f32-s505 — KV write SIMD f32 probe (s505, 2026-12-28)

Disjoint dir on `quill/s505`; shipped `engine-v19-kvauto`
untouched, no promotion (Jon's call), no downloads/VNNI.
Overnight wave23, sibling load high (loadavg1 ~8.5 at write
time, 4 cores) — absolutes steal-affected, paired/CPU-time
medians only, and no sub-1% engine claim will be made.

## Premise audit (before experiment)

"KV write SIMD f32" on the shipped engine, by path:

1. d==128, `--kv f32` (default, Qwen3-0.6B): already SIMD
   since s146 — K RoPE output stored via `Simd<f32,16>`
   `copy_to_slice`, V SIMD-copied in the same chunk loop
   (`engine-v19-kvauto/engine.rt:2845-2860`). s423 confirmed
   this and measured the untouched-path paired ratio 1.0119
   [VM t1] as pure layout/noise; s494 priced the surrounding
   qk-norm/RoPE/KV component (ss-interleave bundle candidate,
   hoist/chunkouter null). Re-probing d==128 f32 copy width
   would duplicate s423/s494 territory.
2. d==128, `--kv f16`: scalar `f32_to_f16` x57,344/token;
   s423 vector candidate exact but parked (paired 0.9864,
   gate >=1.005), s473 confirm inconclusive-noise. Not
   re-litigated here.
3. **d!=128, `--kv f32`: the only remaining scalar f32
   kv_write** (`engine.rt:2758-2759`, per-element
   `kcache[base+i]=k[j*d+i]; vcache[base+i]=v[j*d+i]`).
   s423 bundled a Simd<f32,16> chunk+tail copy for this
   fallback inside its f16 candidate, so it was parked as
   collateral when the f16 conversion missed its gate, and
   it never got an isolated exactness/pricing gate (no
   d!=128 model on VM). Metadata-driven arch support
   (CLAUDE rule 10) means a non-128 head_dim model hits
   exactly this path every layer/token.

Candidate (this dir only): shipped kvauto + ONLY the
d!=128 f32 fallback replaced by Simd<f32,16> 16-chunk copy
+ scalar tail (`transform.py`, anchor-asserted, base sha256
pinned). d==128 both modes and d!=128 f16 are byte-identical
to shipped — deliberately unbundled from s423's f16
conversion so this piece can be judged on its own. No
numerics change: a copy, same values, same addresses.

## Hypotheses

Written and committed before any s505 build/run (Jon rule
12). Metric [VM t1] unless stated.

- H1 exactness, model (pass/fail): chunk+tail copy ==
  scalar copy bit-for-bit for every d in 1..=300, several
  base offsets/pos/nkv, adversarial bit patterns (NaN
  payloads, +-0, subnormals, +-inf, max/min normal), and
  no writes outside `[base, base+d)` (sentinels) —
  `check.py`, 0 mismatches predicted. Why: copy only;
  chunk boundaries partition `[0,d)` exactly.
- H2 exactness, micro + engine (pass/fail): C micro
  memcmp vs scalar reference identical (incl. sentinels)
  for d in {1,15,16,17,31,32,40,63,64,80,96,127,129,192,
  256}; engine pp128/gen128 gen_sha == shipped pins on
  every run, both binaries: f32 `6f9867799d6f` (12 bench
  runs), f16 `4a9dee8c4031` (1 run/binary). Why: d==128
  paths untouched (diff-scope asserted in `check.py`), so
  pins must hold; a pin failure means the transform leaked
  outside the fallback.
- H3 micro speed [VM t1, CPU-time, taskset -c 1]: Simd16
  chunk+tail vs scalar (novec) token-equivalent
  (28 layers x 8 kv heads x K+V, cap-strided cache):
  d=96 ratio >=2.0 (predicted 2-6x), d=64 >=1.8,
  d=40 (2 chunks + 8 tail) >=1.3, d=256 >=2.0. Why:
  scalar is 2 loads + 2 stores per element with indexing;
  chunk form is 2 zmm loads + 2 zmm stores per 16. Cache
  stride (cap*d) and rotating layers keep it from being a
  pure L1 streaming number, hence the wide range. Caveat
  pre-registered: C scalar-novec is a proxy for Rattle's
  scalar loop, not a measurement of it (s423 H4 lesson:
  micro ratio did not transfer for f16 conversion; for a
  pure copy the transfer risk is smaller but real).
- H4 memcpy arm [VM t1, CPU-time]: per-head `memcpy`
  within 0.8-1.25x of Simd16 at d=64/96. Why: glibc memcpy
  at 256-384 B/head is vectorized with call overhead per
  head (448 calls/token-equiv). If memcpy beats Simd16 by
  >1.2x, the follow-up form to try in Rattle is whole-slice
  `copy_from_slice` (currently 0 uses in shipped engine),
  not hand chunks — stated now so it is not a post-hoc
  rescue.
- H5 engine control [VM t1]: paired decode ratio
  cand/base median 0.97-1.03 over 3 ABBA rounds
  (pp128/gen128, taskset -c 1) — layout/noise only, since
  d==128 f32 code is untouched. No speed claim either way
  from this; a median outside the band under sibling load
  is noise evidence, not an effect. A/A-style spread is
  reported, not gated.
- H6 build: both unproved -O3, exactly one known simplify
  note each (`attn_head_prefill_simd_f16`); candidate size
  within +-2 KiB of base (fallback hunk only).

Gate (pre-registered): bundle-worthy iff H1+H2 exact AND
H3 holds at d=64 and d=96 (>=1.8 / >=2.0). Even then: no
standalone promotion — d==128 default path is untouched, so
this only pays on a future d!=128 model; bundle with the
next engine touch (e.g. s494 ss-interleave) or when a
d!=128 model lands, at which point an in-engine paired
bench on that model is the real gate. If H3 fails, the
scalar fallback stands and s423's parked copy is priced
null in isolation too.

## Hypotheses checked

Runs 2026-12-28 02:34-02:41 UTC [VM t1, taskset -c 1],
loadavg1 8.5 at micro, 1.1-7.1 across engine runs
(sibling wave). Hypotheses above not edited. Deviation
disclosed: first build attempt killed — `check.py` arena
shapes were oversized (up to ~29M-element lists); shapes
shrunk (same d range/case count, smaller cap/li) before
the recorded run. Checker bug, not a hypothesis change.
Micro run twice (`micro.txt`, `micro2.txt`); both reported.

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 model exact | 0 mismatches d 1..300 | 1500 cases (d 1..300 x 5 shapes), 0 mismatches, sentinels intact (`check.txt`) | held |
| H2 micro+engine exact | memcmp all d; pins 14/14 | micro exact 15/15 d values all arms; engine pins 14/14 (f32 `6f9867799d6f` x12, f16 `4a9dee8c4031` x2, both binaries); diff window 396B->1090B entirely in d!=128 fallback, prefix 110484B + suffix 217357B byte-identical, cand sha `09790913d2e4` | held |
| H3 micro simd16 vs scalar | d96 >=2.0, d64 >=1.8, d40 >=1.3, d256 >=2.0 | run1/run2: d64 2.46/2.59x, d96 2.23/2.24x, d40 1.14/1.44x, d192 1.79/1.83x, d256 1.79/1.87x; A/A 0.96-1.01x; us/token-equiv scalar->simd16 d96 35.7->15.7, d64 28.5->10.9 | gate shapes held (d64, d96 both runs); d256 FAILED (<2.0, stride/cache-bound at large d), d40 inconclusive (run spread straddles 1.3, tail+stride) |
| H4 memcpy vs simd16 | 0.8-1.25x at d64/96 | memcpy/simd16 d64 0.91/0.88, d96 0.75/0.74, d40 1.18/1.18 | FAILED low at d96 — in the good direction: hand Simd16 beats per-head memcpy there; no copy_from_slice follow-up triggered (>1.2x nowhere except d40 at 1.18) |
| H5 engine control ratio | median 0.97-1.03, no claim | round ratios 0.8787/1.0691/1.1727, median 1.0691, decode absolutes 11.7-20.9 tok/s at load1 1.1-5.7 | FAILED as predicted-range, interpreted as pre-registered: noise, not effect — d==128 code byte-identical (H2 scope), spread 0.29 across rounds is sibling steal; no engine speed claim either way |
| H6 build | 1 simplify note each, size +-2 KiB | 1 each (`attn_head_prefill_simd_f16`); base 870,336 B, cand 874,432 B (+4,096 B) | simplify held; size FAILED (+4 KiB = one page granularity step, fallback hunk only) |

## Verdict: BUNDLE-WORTHY (gate passed), no promotion

Pre-registered gate met: H1+H2 exact, H3 >=1.8/>=2.0 at
d=64/96 in both micro runs (2.46-2.59x / 2.23-2.24x
[VM t1 CPU-time], A/A ~1.00). The only scalar f32 kv_write
left in shipped kvauto (d!=128 fallback) now has an
isolated, exact Simd<f32,16> chunk+tail candidate
(`engine.rt` sha `09790913d2e4`, +16 lines, f16 and d==128
byte-identical), unbundled from s423's parked f16
conversion. Saving at d=96 ~20 us/token-equiv in the C
model (35.7->15.7) — C-proxy caveat from H3 stands; the
real number needs a d!=128 model in-engine, which does
not exist on VM yet.

Not a standalone promotion: default d==128 path untouched
(engine control is noise, H5), so this pays only when a
d!=128 head_dim model lands or bundled with the next
engine touch (e.g. s494 ss-interleave). d=256 (1.8x) and
d=40 tail shapes gain less — if a future model is d>=192,
re-price in-engine before assuming the d64/96 ratio.
Files: transform.py, engine.rt, check.py/check.txt,
micro.c/micro.txt/micro2.txt, build.sh/build.log,
bench.py/run.log/results.jsonl. Binaries /tmp/s505
(not committed).
