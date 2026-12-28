# perf-kvq8tail — per-dimension q8 KV + f16 recent tail (s422, Rank 19)

Flag-only candidate design + Python quality-proxy prototype on a real
KV dump. No shipped-engine change, no promotion. Prior art in-repo:
s150 `perf-kvq8/` (per-row q8 synthetic: fast, quality assumed),
s203 `perf-real-kv/` (per-row q8 **fails** real KV: cos_min
0.34–0.43, KL_max 1.2–1.7; per-channel K scales per 128-token block
+ per-row V q8 **pass**: cos_min 0.995–0.998, KL_max 1.0–2.0e-3 at
ctx≈2.2k). This row adds the missing piece from the CPU-llms design:
keep the most recent T tokens in f16, quantize only older tokens
per-dimension. Gate from the row: ppl/QA vs f16, bytes/token,
hypotheses first.

## Design under test (deployable/streamable form)

- Older tokens, in aligned 128-token blocks: K q8 with one symmetric
  scale per (layer, kv-head, channel, block) — "per-dimension";
  V q8 with one symmetric scale per (layer, kv-head, token) row
  (KIVI-style split; s203 showed V per-row is not the failure).
  A block is quantized only once it has fully aged out of the tail,
  so effective f16 tail is T..T+127 tokens; block scales are computed
  from that block's tokens only (no future-token leakage).
- Recent tail: last T tokens stored f16 for both K and V,
  T ∈ {32, 64, 128, 256}; T=0 (no tail) is the s203 baseline.
- Controls: all-f16 (gate reference), per-row q8 + tail128 (does a
  tail rescue the s203 failure?), K-chan128+V-chan128+tail128
  (per-dimension for V too).
- Scales stored f16, symmetric, no zero-point. Bytes/token below is
  exact arithmetic for Qwen3-0.6B shape (28L × 8kv × d128), counted
  in the script, including scale storage and block rounding of the
  tail; no alignment padding assumed.
- Method: reuse s203's `--dump-kv` engine (engine-v17 + dump,
  generation arithmetic untouched) on two real prompts (prose/code,
  ~3000 B each, ctx≈1k — shorter than s203's 2.2k to fit VM memory
  tonight), replay attention in f64 in Python (`replay_tail.py`),
  metrics per (decode step, layer, q-head) vs f32 **and vs f16**:
  cos_min/mean of attention output, KL(p_ref‖p_var) max/mean,
  relL2, max |score err|. [VM t1] for the dump; quality only, no
  speed claim (per-channel scales break the pure integer dot —
  s203 speed caveat stands, unmeasured here).

## Hypotheses

Written and committed before any s422 run (Jon 2026-12-28 00:45 IST,
CLAUDE rule 12). Quality numbers are a labelled proxy (attention
replay on dumped KV), **not** ppl/QA; the row's ppl/QA-vs-f16 gate
needs an engine flag implementation and is expected to remain owed
after this prototype — H6 states that explicitly.

- H1 (bytes, exact): q8 region = 58,240 B/token (57,344 data +
  448 K block scales amortized + 448 V row scales, f16 scales);
  f16 = 114,688 B/token. With tail128 the average at ctx4096 is
  60,004 B/token (1.91× smaller than f16) and at ctx32768 is
  58,461 B/token (1.96×); tail256 at ctx4096 is 61,768 (1.86×).
  Why: tail cost is a fixed 128×56,448 B spread over ctx; the
  saving vs f16 is ~1.9× at any ctx ≥ 4k, never the naive 2×.
- H2 (gate vs f16, proxy): every per-dimension variant (T=0..256)
  passes the s150 gate against **both** f32 and f16 references on
  both prompts: cos_min ≥ 0.99 and KL_max ≤ 1e-2. Why: s203
  kchan128-vtok already passed vs f32 at ctx2.2k with 5–10× KL
  margin, f16 is within KL ~7e-6 of f32, and a tail only removes
  quantization error. If this fails at ctx≈1k, per-dim q8 is dead
  regardless of tail.
- H3 (tail helps the average, not the worst cell): tail128 vs T=0
  cuts KL_mean and relL2 by ≥2× (recent tokens carry most attention
  mass), but cos_min and KL_max improve by <2×, because s203's
  worst cells are early-layer/sink-driven where the damaging tokens
  are old, not recent. A tail is therefore insurance for average
  quality and short-ctx behaviour, not a worst-case fix.
- H4 (diminishing tail): tail256 improves KL_mean over tail128 by
  <30% while costing +1,764 B/token average at ctx4096; tail64
  captures ≥70% of tail128's KL_mean improvement. Expected pick if
  integrated: T=64 or 128, chosen on bytes, not quality.
- H5 (controls): per-row q8 + tail128 still **fails** the gate
  (cos_min < 0.9) — the tail cannot rescue quantizing the sink/early
  tokens per-row. V per-dimension (chan128) vs V per-row at tail128
  differs negligibly (KL_max within 2×, both pass): V scheme is a
  bytes/speed choice, not quality. V-chan128 is also cheaper:
  57,792 vs 58,240 B/token in the q8 region (V scales amortize).
- H6 (honest limit): this prototype cannot settle ppl/QA vs f16 or
  speed. Even if H2–H5 hold, integration stays gated on (a) an
  engine `--kv q8tail` flag with ppl/QA vs `--kv f16` at
  ctx128/1k/4k, and (b) a quiet-machine paired attention-speed
  measurement vs f16-KV, since per-dimension scales forfeit the
  integer-dot speed that made s150 q8 attractive. Expected verdict
  shape: "bytes win ~1.9× vs f16 at long ctx, quality proxy passes,
  ship decision = Jon's, flag-only."

## Results (2026-12-28, [VM t1] dump, quality proxy only)

Real dumps: prose prompt_len=1110, code prompt_len=1096, gen 17 →
16 decode Q steps, ctx≈1.1k at last Q (shorter than s203's 2.2k;
tail512 is ~46% of ctx here, so its quality is an upper bound on
what it buys at long ctx, and its bytes at this ctx are poor).
Full tables + exact bytes table: `results.txt`, rerun `./run.sh`
(build rc=0, no simplify notes; dumps gitignored, regenerated).
Design correction found while implementing (Before section left
untouched): an exact token-granular tail requires T ≥ K scale-block
size — the block must be complete before its first token ages out —
so T=32/64 with block128 scales would round up to an effective
128 tail. Tested instead: block128 tails {0,128,256,512} exact,
plus block32+tail64 exact.

Vs f16 (gate reference; vs f32 nearly identical, `results.txt`),
cos_min / KL_max / KL_mean / relL2, prose then code:

| variant | prose | code | gate |
|---|---|---|---|
| f16 (vs f32) | .99999 / 9.9e-6 / 3.5e-7 / 6.8e-4 | .99999 / 7.2e-6 / 3.2e-7 / 5.3e-4 | PASS |
| perdim-tail0 | .99801 / 2.12e-3 / 7.92e-5 / 9.97e-3 | .99860 / 1.38e-3 / 6.87e-5 / 9.31e-3 | PASS |
| perdim32-tail64 | .99877 / 1.09e-3 / 4.05e-5 / 7.23e-3 | .99915 / 8.13e-4 / 2.90e-5 / 6.55e-3 | PASS |
| perdim-tail128 | .99808 / 1.19e-3 / 5.48e-5 / 8.14e-3 | .99883 / 1.14e-3 / 3.85e-5 / 7.06e-3 | PASS |
| perdim-tail256 | .99810 / 1.19e-3 / 5.21e-5 / 8.08e-3 | .99886 / 1.11e-3 / 2.78e-5 / 6.42e-3 | PASS |
| perdim-tail512 | .99810 / 8.41e-4 / 3.98e-5 / 7.58e-3 | .99887 / 1.11e-3 / 2.67e-5 / 6.42e-3 | PASS |
| perdimV-tail128 (V chan128) | .95972 / 1.19e-3 / 5.48e-5 / 2.01e-2 | .95461 / 1.14e-3 / 3.85e-5 / 2.14e-2 | **FAIL cos** |
| perrow-tail128 | .81187 / 4.53e-1 / 4.49e-3 / 2.31e-2 | .80328 / 5.13e-1 / 4.10e-3 / 2.02e-2 | **FAIL** |

Bytes/token exact (script-counted, f16 scales): q8 region 58,240
(block128; perdimV identical, see H5) or 59,584 (block32);
f16 114,688. Average with tail: ctx4096 tail128 = 60,004
(1.911× vs f16), tail256 = 61,768 (1.857×), block32+tail64 =
60,445 (1.897×); ctx32768 tail128 = 58,460.5 (1.962×),
block32+tail64 = 59,691.6 (1.921×). At ctx1024 tail128 is only
1.756× — the tail is a fixed cost, worth it only at long ctx,
same shape as `--kv auto`'s cap≥4096 logic.

## Hypotheses checked

- H1 **held exactly**: 58,240 B/tok q8 region; ctx4096 tail128
  60,004 (1.911×), tail256 61,768; ctx32768 tail128 58,460.5
  (1.962×). Bytes win vs f16 is ~1.9× at ctx≥4k, never 2×.
- H2 **held** for the design as specified (K per-dimension, V
  per-row): all tails 0–512 pass cos_min ≥ 0.99 / KL_max ≤ 1e-2
  vs both f32 and f16 on both prompts (worst cos_min 0.99794,
  worst KL_max 2.12e-3, ~5× margin). Caveat: ctx≈1.1k here vs
  s203's 2.2k pass; long-ctx quality still extrapolates.
- H3 **half failed**: tail128 vs tail0 cut KL_mean only 1.44×
  (prose) / 1.78× (code) and relL2 1.23×/1.32×, not ≥2× — at
  ctx≈1.1k the error is dominated by old-token K error and
  everywhere V error, not recent tokens. Second half held:
  cos_min barely moved (.99801→.99808 prose), KL_max improved
  1.78×/1.21× (<2×), scoreErr_max unchanged by tail (0.156/0.141,
  worst score error is on an old token). Belief to drop: "recent
  tail is where the quality is" — it is modest insurance.
- H4 **mostly held / partly untestable as written**: tail256 over
  tail128 improved KL_mean 5% (prose) / 28% (code), <30% as
  predicted, for +1,764 B/tok at ctx4096. The tail64 clause was
  untestable with block128 (rounds to effective 128, see design
  correction); the block32+tail64 substitute beat tail128 outright
  (KL_mean 4.05e-5 vs 5.48e-5 prose, 2.90e-5 vs 3.85e-5 code;
  best cos_min of any q8 variant) for +441 B/tok at ctx4096.
  Finding: **finer K scale blocks buy more quality per byte than
  a longer tail.** Expected pick changes to block32+tail64, or
  block128+tail128 if bytes at 32k ctx dominate.
- H5 **split**: per-row+tail128 still fails hard (cos_min
  0.80–0.81 < 0.9, KL_max ~0.5) — tail cannot rescue per-row, as
  predicted. V per-dimension clause **failed**: V chan128 fails
  the cos gate (0.955–0.960) with relL2 ~2.7× the V-row variant
  at identical KL (K unchanged), and it is **not** cheaper —
  V-row scales (224×2 B) and V-chan128 scales (28,672×2/128 B)
  are both exactly 448 B/tok; my 57,792 figure was wrong.
  Rule: K per-dimension, V per-row, no exceptions in this design.
- H6 **stands**: ppl/QA vs f16 and speed are unmeasured; this is
  an attention-replay proxy at ctx≈1.1k, 16 decode steps, 2
  prompts. The row's ppl/QA gate remains owed.

## Recommendation (flag-only, Jon's call, no promotion)

Worth an engine `--kv q8tail` flag prototype only if long-ctx
(≥4k) memory is a target: ~1.9× smaller KV than f16 with proxy
quality passing at 5× KL margin. Design to implement:
K q8 per-(layer,kvhead,channel) scales over 32-token blocks,
V q8 per-(layer,kvhead,token) row scales, f16 tail 64
(59,584 B/tok q8 region; 60,445 avg at ctx4096, 1.897× vs f16) —
or block128+tail128 (58,240; 60,004 at ctx4096) if minimizing
bytes at very long ctx matters more than the quality margin.
Gates before any ship discussion: (1) ppl/QA vs `--kv f16` at
ctx128/1k/4k in-engine (the row gate, still owed); (2) quiet
paired attention speed vs f16-KV [machine+threads labelled] —
per-dimension scales forfeit s150's integer dot, so this may be a
bytes-only win that is slower than f16; (3) quantize-on-age-out
cost measured (block32 = 4× the scale computations of block128).
Do not integrate per-row q8 or V-per-dimension in any form.
