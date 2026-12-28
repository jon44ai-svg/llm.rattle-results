# engine-v19-kvq8perdim (s500) — KV q8 per-dim candidate

Candidate only, flag-only, no promotion (Jon's call). Shipped
`engine-v19-kvauto` + opt-in `--kv q8tail`, the s422
(`perf-kvq8tail/`) recommended design implemented in-engine:
K q8 with one symmetric f16 scale per (layer, kv-head, channel,
32-token block) — per-dimension; V q8 with one symmetric f16
scale per (layer, kv-head, token) row (s422: V per-dimension
fails the cos gate, never); most recent tokens in an f16 tail
ring (96-token ring = block32+tail64, the streaming minimum;
q8 storage allocated only for cap-64 tokens that can age out; a 32-token K block is quantized only once
it has aged past a 64-token tail, i.e. at write pos = block+96,
from ring contents only — no future-token leakage). Default
f32 and explicit f16/auto unchanged; last `--kv` flag wins.

Streaming semantics: q8tail disables chunked batched prefill
(`can_batch=false`), so prefill runs token-sequentially and
every query sees exactly the aged-out q8 blocks + f16 tail a
streaming decoder would. That makes `--score` ppl and decode
the same numerics, at a known prefill-speed cost (H6). A
chunk-aware conversion path is a separate row if this candidate
passes quality/bytes.

## Hypotheses

Written and committed before any s500 build/run (Jon
2026-12-28, CLAUDE rule 12). All runs [VM t1], taskset -c 3,
Qwen3-0.6B-Q4_K_M unless labelled tiny-probe. Machine is
contended by parallel waves: identity/quality/bytes gates are
contention-proof; speed is paired interleaved ratios only,
absolutes labelled steal-affected.

- H1 (bytes, exact): banner `kv_bytes_token` for q8tail =
  ceil(allocated/cap) where allocated = K+V q8 data
  (2·L·NKV·cap·D B) + K scales (L·NKV·ceil(cap/32)·D·2 B) +
  V scales (L·NKV·cap·2 B) + f16 tail rings
  (2·L·NKV·128·D·2 B). Qwen3-0.6B shape (28L×8kv×d128):
  cap4096 → 60,032 B/token (1.911× smaller than f16's
  114,688); cap256 → 65,792. Why: q8 data 57,344 + K scales
  1,792 + V scales 448 amortized, ring 1,835,008 B fixed
  (448 B/token at cap4096, 7,168 at cap256). Matches s422's
  ~1.9× at ctx≥4k, never naive 2×.
- H2 (tail exactness): a run whose cap ≤ 96 never quantizes
  (first age-out at write pos 96), so Paris chatml gen20
  `--kv q8tail` gen ids are bit-identical to `--kv f16`
  (same f16 tail values, scalar-order attention may differ
  from f16 SIMD pair order — if ids differ, that order
  difference, not quantization, is the cause and must be
  isolated with `--attn exact` f16). Why: tail stores the
  identical f32→f16 RNE values as kvf16.
- H3 (quality, ppl gate owed by s422): `--score` Gettysburg
  (315 scored) q8tail vs f16: |Δmean_nll| ≤ 0.01 pass line,
  expected ≤ 0.003. Why: s422 replay proxy at ctx≈1.1k gave
  KL_max 1.09e-3 / KL_mean 4.05e-5 for block32+tail64 vs
  f16; teacher-forced NLL shift should be far under 1%.
  Also pp128/gen128 q8tail vs f16 gen-id agreement ≥ 90%
  (first divergence, if any, after pos 96) and Paris text
  still correct in chatml gen20.
- H4 (modes unchanged): default/auto-below-T pp128/gen128
  gen_sha `6f9867799d6f`, explicit f16 `4a9dee8c4031`
  (shipped pins); `--kv q8` and other bad values reject
  exit 1 naming `(f32|f16|auto|q8tail)`; last `--kv` wins
  both orders. Why: transform only adds a mode branch.
- H5 (decode speed, paired): interleaved ABAB [VM t1],
  prompt = pp128 ids ×8 (1024) + gen64, decode tok/s ratio
  q8tail/f16 median in 0.65–1.05. Why: q8 halves KV bytes
  vs f16 but per-dim K scales forfeit the integer dot
  (s203/s422 caveat) — SIMD i8→f32 cast + scale multiply
  per element, pair-shared across the GQA group; attention
  is roughly a third of decode at ctx1k, so even a 2×
  attention slowdown is ~0.75× overall. A ratio < 0.65
  makes this bytes-only even for decode; > 1.05 would mean
  bandwidth was the binding constraint.
- H6 (prefill penalty, honest limit): q8tail prefill tok/s
  at pp1024 is < 0.6× f16 batched prefill (token-sequential
  matvec vs chunked matmat). This candidate is therefore
  NOT ship-ready as-is regardless of H3/H5; ship would need
  chunk-aware age-out conversion preserving streaming
  numerics (or a defined prefill-f16→convert semantics with
  its own quality gate). No promotion without Jon.
- H7 (build): unproved -O3 build succeeds with at most the
  one known simplify note (`attn_head_prefill_simd_f16`);
  tiny-probe GGUF (d≠128 scalar path) q8tail run crossing
  pos 96 completes rc=0 with banner kv=q8tail. Why: scalar
  fallback is generic-d; SIMD pair path is d=128/group=2
  only, mirroring f16 dispatch.

## Results (2026-12-28, [VM t1], contended)

Build: unproved -O3, 915,728 B, exactly one known simplify
note (`attn_head_prefill_simd_f16`). Gates `gates.txt`
(check.py, 1 FAIL = H3 agreement metric, below), paired bench
`bench.txt` (bench.py ABBA). Loadavg 1m ranged 1.6-9.0 during
runs (parallel waves): absolutes are ~5x off quiet-machine
values, only paired ratios and identity/quality numbers are
claims. Design correction while implementing (Before section
untouched): tail ring is 96 tokens, not 128 (block32+tail64
is the streaming minimum; age-out at pos=block+96 runs before
the ring slot is overwritten), and q8/scale storage is
allocated for cap-64 tokens only. My H1 ring arithmetic was
also wrong (ring128 fixed cost is 14,680,064 B, not
1,835,008 B — dropped the NKV factor).

Quality/identity: Paris q8tail ids bit-identical to f16
(sha `1b5d1aac0789`, "The capital of France is **Paris**.").
pp128/gen128 f32 pin `6f9867799d6f` and f16 pin
`4a9dee8c4031` exact; q8tail sha `736eaa9c48b4`, first gen
divergence vs f16 at idx65 (pos193), 66/128 positional
agreement. Gettysburg `--score` (315 scored): f16
mean_nll 3.088904 ppl 21.9530 top1 127/315; q8tail
mean_nll 3.098277 ppl 22.1597 top1 127/315; dnll +0.009373
(+0.94% ppl). Banner bytes exact at cap256 (87,696) and
cap560 (72,487); cap4096 allocated = 61,341 B/token by the
same formula (1.870x vs f16 114,688; not run at cap4096).
Tiny probe q8tail gen150 crossing age-out rc=0; bad `--kv q8`
rejects exit 1; last-flag-wins both orders.

Paired speed [VM t1] ABBA pp512 (pp128 ids x4) gen48,
EOS at gen18 in all four runs, decode over 17 steps at
ctx~512: f16 decode med 6.85 tok/s, q8tail 4.62, ratio
**0.6745**; prefill med 13.00 vs 7.66, ratio **0.5892**;
gen agreement 18/18. The pre-registered pp1024/gen64 form
was attempted first and abandoned: EOS at gen18 and a
211 s contended f16 wall — H5/H6 numbers above are the
pp512 substitute, labelled as such, and need a quiet-machine
rerun before any ship discussion.

## Hypotheses checked

- H1 **failed as written, corrected design measured**:
  predicted cap4096 60,032 / cap256 65,792. Actual allocated
  (ring96 + qcap=cap-64): cap4096 61,341 B/token (1.870x vs
  f16), cap256 87,696 (banner-verified), cap560 72,487
  (banner-verified). Two errors in Before: ring fixed cost
  understated 8x, and cap256 sum arithmetic. Belief update:
  bytes win is ~1.87x at ctx4k and only exceeds f16 parity
  above cap~230; quote allocated bytes including ring, never
  s422's logical-tail accounting, for engine decisions.
- H2 **held exactly**: Paris cap60 q8tail ids == f16 ids,
  Paris correct. Tail storage is bit-identical f16.
- H3 **split**: ppl pass line held (dnll +0.009373 <= 0.01)
  but the expected <=0.003 **failed** — in-engine cost is
  ~3x the s422 replay-proxy expectation at ctx316, top1
  unchanged 127/315. Gen agreement >=90% **failed as
  written** (66/128) but the metric is flawed: first
  divergence at idx65 means a 65-token identical prefix,
  after which positional agreement measures a different
  continuation, not quality. Use prefix length + ppl; do
  not reuse positional agreement over long greedy gens.
  Quality verdict: usable, near the pass line, not free —
  a ctx1k/4k score run on a quiet machine is still owed
  before ship talk (s422 gate only partly discharged).
- H4 **held**: f32/f16 pins exact, `--kv q8`/`q8tail2`
  reject naming `(f32|f16|auto|q8tail)`, last flag wins.
- H5 **held at the low edge, substitute form**: decode
  ratio 0.6745 in predicted 0.65-1.05, but at pp512/gen18
  contended, not pp1024/gen64. Per-dim dequant cost is
  real: q8tail decode is slower than f16 despite 1.58x
  fewer KV bytes at cap560. Bytes-only win for decode
  unless a faster dequant/integer form appears; quiet
  paired rerun owed.
- H6 **held**: prefill ratio 0.5892 < 0.6 (token-sequential
  by design). Not ship-ready: chunk-aware age-out
  conversion (or defined prefill-f16-then-convert semantics
  with its own quality gate) is a prerequisite row.
- H7 **held**: build green, one known simplify note; tiny
  scalar path crosses age-out rc=0.

## Recommendation (candidate only, Jon's call, no promotion)

Keep as flag-only candidate. It discharges s422's in-engine
existence + first ppl point: 1.87x KV bytes at ctx4k,
dnll +0.0094 at ctx316, Paris/tail exact, modes untouched.
Blockers before any ship discussion, in order: (1) chunked
prefill conversion preserving streaming numerics (H6);
(2) quiet-machine paired decode at ctx1k/4k + score ppl at
ctx1k/4k (H3/H5 reruns); (3) faster dequant if decode speed
matters — current form trades ~33% decode speed for bytes.
Do not integrate per-row q8 or V-per-dimension (s203/s422).
