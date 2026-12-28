# bench-s499-kv-f16tail-hybrid — KV f16 tail hybrid quality (s499)

Question: all-f16 KV (shipped opt-in `--kv f16`, s149/s188/s314)
halves KV bytes but rounds every token; greedy ids diverge from
f32 (pp128 idx17) and per-token |dNLL| is large though unbiased
(s188). Does a hybrid — f16 for old tokens, exact f32 for a
recent tail — buy back most of the f32 quality for a few percent
more bytes than all-f16? And the literal reading, f32 old + f16
tail: is it ever not dominated? No shipped-engine change, no
promotion; flag-only candidate evidence. Disjoint: this dir +
s499 kanban row only.

Prior art: s422 `perf-kvq8tail/` (per-dim q8 old + f16 tail,
quality proxy PASS; all-f16 vs f32 there: cos_min .99999,
KL_max 9.9e-6/7.2e-6, KL_mean 3.5e-7/3.2e-7, relL2
6.8e-4/5.3e-4, prose/code ctx~1.1k). s188 ppl/QA gate FLAG-pass
for all-f16. This row is the f16/f32 split s422 did not test.

Method (planned): reuse s203/s422 `--dump-kv` engine
(`perf-real-kv/engine.rt`, read-only) on the same two prompts
(prose = docs/FINDINGS head, code = engine-v17 slice, 3000 B,
ctx~1.1k, gen 17 → 16 decode Q steps), replay attention in f64
(`replay_hybrid.py`, adapted from s422 `replay_tail.py`).
Variants vs f32 reference, per (step, layer, q-head):
cos_min/mean, KL(p_f32||p_var) max/mean, relL2, max |score err|;
plus mean attention mass in the last-128 tail (explanatory).
Variants: f16-all; f16-old+f32-tail T in {32,64,128,256,512};
f32-old+f16-tail T in {128,256} (literal); K-f16-only and
V-f16-only (all tokens, error attribution); K-f32-tail128+
V-f16-all and K-f16-all+V-f32-tail128 (half-tail hybrids).
[VM t1] dump; quality proxy only, no speed claim, timings not
quoted (sibling load).

Admission gate: start build/dump only if MemAvailable
>= 900 MiB (model 379 MiB + ctx1.1k f32 KV ~246 MiB + replay);
below that, park as honest no-run (cf. s420 ctx4096 gate).

## Hypotheses

Written and committed before any s499 build/run (Jon 2026-12-28
00:45 IST, CLAUDE rule 12). Quality = attention-replay proxy on
dumped KV, not ppl/QA (H6).

- H1 (bytes, exact arithmetic, Qwen3-0.6B 28Lx8kvxd128):
  f16-old+f32-tail128 averages 118,272 B/token at ctx4096
  (+3.125% vs all-f16 114,688; 1.939x smaller than f32
  229,376), tail256 121,856 (+6.25%), tail128 at ctx32768
  115,136 (+0.39%). Literal f32-old+f16-tail128 at ctx4096 is
  225,792 B/token — only 1.5625% under f32. Why: tail delta is
  a fixed T x 114,688 B spread over ctx.
- H2 (tail buys back average quality): f16-old+f32-tail128
  cuts KL_mean to <=0.5x all-f16 and relL2 to <=0.8x all-f16
  vs f32 on both prompts. Why: recent tokens carry most
  attention mass (s422 H3 held for q8: tail128 cut KL_mean
  ~1.4-1.8x there), and here the tail error goes to exactly
  zero, not f16. Pass/fail line is the 0.5x/0.8x pair, both
  prompts.
- H3 (worst cell does not follow): cos_min stays >=0.9999 for
  every hybrid (already at ceiling for all-f16, uninformative)
  and KL_max at tail128 improves <2x vs all-f16, because the
  worst cells are early-layer/sink-driven where damaging
  tokens are old (s422 H3 pattern). A tail is average-quality
  insurance, not a worst-case fix.
- H4 (diminishing tail): tail64 captures >=60% of tail128's
  KL_mean improvement over all-f16; tail256 improves KL_mean
  over tail128 by <30% while costing +3,584 B/token average
  at ctx4096. Expected pick if integrated: T=64 or 128.
  Caveat: at ctx~1.1k here tail512 is ~46% of ctx, so its
  quality is an upper bound on long-ctx value.
- H5 (literal f16 tail is dominated): f32-old+f16-tail128
  KL_mean is 0.3-0.8x all-f16 (recent tokens carry the mass,
  so rounding only them keeps much of the error) at ~1.91x
  the bytes of f16-old+f32-tail128 at ctx4096 (225,792 vs
  118,272). If H2 also holds, the literal form is dominated
  on both axes and should not be built.
- H6 (K/V attribution + half-tail): V-f16-only KL is exactly
  0 (V rounding cannot change scores p; identity check on
  the replay). K-f16-only KL_mean >=70% of all-f16 KL_mean
  (K drives score error); V-f16-only relL2 >=50% of all-f16
  relL2 (V drives output error). Therefore K-f32-tail128+
  V-f16-all (116,480 B/token at ctx4096, +1.5625% vs f16)
  retains >=70% of the full tail128 KL_mean improvement at
  half the tail byte cost.
- H7 (honest limit): this proxy cannot settle ppl/QA or
  greedy-id divergence vs f32, and says nothing about speed
  (mixed-precision attention dispatch cost unmeasured).
  Even if H2/H6 hold, integration stays gated on an engine
  `--kv f16tail128` (or K-only variant) flag with ppl/QA +
  gen_sha divergence point vs f32/f16 and a quiet paired
  decode bench [VM t1]. Expected verdict shape: "tail128
  recovers >=half the average f16 error for +3.1% bytes at
  ctx4k; ship decision = Jon's, flag-only."

## Amendment hypotheses (head hybrid, before amendment run)

Post-hoc motivated by the main run (tail128 KL_mean only
0.787/0.714x all-f16, tail mass 0.28/0.37; literal f32-old
0.215/0.294x): error looks old-token/sink dominated, so protect
the head instead of the tail at identical byte cost. Written
before the amendment replay (same dumps, new variants:
f32-head{32,128,256}+f16-rest, K-f32-head128+V-f16-all).

- A1: f32-head128 KL_mean <=0.60x all-f16 on both prompts and
  beats f32-tail128 (0.787/0.714). Why: sink/early tokens
  carry the damaging f16 score error (worst cell unchanged by
  any tail in prose). If A1 fails, old-token error is diffuse
  and no small f32 island fixes it.
- A2: head32 captures >=50% of head128's KL_mean improvement
  over all-f16 (sink concentrated in first tokens).
- A3: K-f32-head128+V-f16-all KL_mean identical to full
  f32-head128 (V cannot affect KL, H6 identity), relL2 within
  5% relative; bytes 116,480 B/token at ctx4096.
- A4 (bytes, exact): f32-head128 = f32-tail128 =
  118,272 B/token at ctx4096 (+3.125% vs f16); head-vs-tail
  is a pure placement choice at equal cost.

## Results (2026-12-28, [VM t1] dump, quality proxy only)

Real dumps, same prompts/shape as s422: prose prompt_len=1110,
code 1096, gen 17, 16 decode Q steps, ctx~1.1k. Build rc=0, no
simplify notes (`build.log`); admission MemAvailable 1.68 GiB at
start. First attempt ran under `nice -n 10` and was killed/
restarted at parity (prefill chunk 150 s vs ~25 s); dumps and
replay are from the restart. Full tables: `results.txt`,
amendment rerun `results_amendment.txt` (main variants
bit-identical across both replays). Rerun `./run.sh` (dumps
gitignored, regenerated).

Vs f32, KL_mean ratio to all-f16 / relL2 ratio, prose then code
(all-f16 itself: KL_mean 3.53e-7/3.22e-7, relL2 6.83e-4/5.30e-4,
cos_min .99999 — reproduces s422):

| variant | prose KLm, relL2 | code KLm, relL2 |
|---|---|---|
| f16old-f32tail32 | .819, .946 | .782, .930 |
| f16old-f32tail64 | .810, .946 | .745, .924 |
| f16old-f32tail128 | .787, .941 | .714, .922 |
| f16old-f32tail256 | .766, .939 | .608, .886 |
| f16old-f32tail512 | .673, .921 | .597, .886 |
| f32old-f16tail128 (literal) | .215, .377 | .294, .425 |
| Kf16-only | 1.000, .975 | 1.000, .963 |
| Vf16-only | .000, .217 | .000, .272 |
| Kf32tail128-Vf16 | .787, .958 | .714, .953 |
| **f32head32-f16rest** | **.518, .542** | **.494, .572** |
| **f32head128-f16rest** | **.471, .499** | **.463, .513** |
| f32head256-f16rest | .449, .495 | .434, .482 |
| **Kf32head128-Vf16** | **.471, .506** | **.463, .522** |

Mean f32 attention mass in tail: T128 0.285 prose / 0.368 code
(T32 already 0.244/0.292; the rest is sink/old mass).

## Hypotheses checked

- H1 bytes: **held** (script-counted, `results.txt`): tail128
  118,272 B/token ctx4096 (+3.12% vs f16, 1.939x vs f32),
  tail256 121,856, tail128 ctx32768 115,136; literal
  f32old-f16tail128 225,792 (-1.56% vs f32).
- H2 tail buys back quality: **failed.** Tail128 KL_mean
  0.787/0.714x all-f16 (predicted <=0.5x), relL2 0.941/0.922x
  (predicted <=0.8x). Even tail512 (~46% of ctx here) only
  reaches 0.673/0.597 KLm. Recent tokens hold only 28-37% of
  attention mass at T128; f16 error is old-token dominated,
  opposite of the q8 case (s422) where tail error was the
  large term. A f32 tail is poor value: +3.1% bytes for
  ~21-29% KLm and ~6-8% relL2.
- H3 worst cell: **held.** cos_min >=.99999 everywhere;
  KL_max tail128 unchanged in prose (9.86e-6, worst cell
  step6/layer16/head10 untouched by any tail) and 1.59x
  better in code (7.22e-6 -> 4.54e-6), both <2x.
- H4 diminishing tail: **held, vacuously.** Tail64 captures
  ~89% of tail128's (small) KLm improvement both prompts;
  tail256 adds 2.7%/14.8% over tail128 (<30%). Placement,
  not size, is the lever (amendment).
- H5 literal f16 tail dominated: **failed as stated.**
  KL_mean 0.215/0.294x all-f16, below the predicted 0.3-0.8
  range — protecting old tokens is worth far more than
  predicted. It is still pointless as compression (-1.56%
  bytes vs f32 at ctx4096), but it is not quality-dominated
  by the tail hybrid; the dominance argument collapses
  because H2 failed. Its real content: old-token f16 error
  is the main term, which the amendment exploits cheaply.
- H6 K/V attribution: **split.** V-f16-only KL exactly 0 and
  K-f16-only KL_mean = 1.000x all-f16: held (K is all of the
  score error). V-f16-only relL2 0.217/0.272x, predicted
  >=0.5x: **failed** — K-driven p shift also dominates output
  error. K-f32tail128+V-f16 retains 100% of tail KLm gain
  (identical KLm, relL2 0.958/0.953 vs 0.941/0.922): held.
  Corollary: protect K only; V f16 everywhere is nearly free.
- H7 honest limit: **held.** Proxy only; ppl/QA, greedy
  divergence point, and mixed-precision dispatch speed all
  still owed before any flag. No promotion; Jon's call.

## Amendment hypotheses checked

- A1 head128: **held.** KL_mean 0.471/0.463x all-f16
  (<=0.60 predicted), relL2 0.499/0.513x — at the same
  118,272 B/token ctx4096 as tail128, which managed only
  0.787/0.714 KLm and 0.941/0.922 relL2. Head placement is
  ~1.7x the KLm gain and ~8x the relL2 gain of tail
  placement at equal bytes.
- A2 head32: **held.** KLm 0.518/0.494, capturing ~91%/94%
  of head128's improvement; relL2 0.542/0.572. The sink is
  concentrated in the first ~32 tokens. Head32 costs
  115,584 B/token at ctx4096 (+0.78% vs f16).
- A3 K-only head: **held.** K-f32head128+V-f16 KLm identical
  to full head128 (0.471/0.463), relL2 within +1.4%/+1.8%
  relative, at 116,480 B/token ctx4096 (+1.56% vs f16).
  K-f32head32+V-f16 (untested, arithmetic 115,136 B/token,
  +0.39%) is the obvious next variant.
- A4 bytes: **held** (exact, H1 table).

## Verdict: f32 tail NO; f32 K-head candidate YES (flag-only)

Do not build `--kv f16tail`: the recent tail is the wrong end.
The hybrid worth an engine flag is **K f32 for the first
32-128 tokens, f16 elsewhere (V f16 all)**: halves the average
f16 attention error (KLm ~0.47x, relL2 ~0.51x at head128;
~0.50x/0.55x at head32) for +0.4-1.6% KV bytes vs all-f16 at
ctx4096, shrinking with ctx. Caveats: ctx~1.1k proxy, 2
prompts, 16 decode steps; head benefit at ctx4k+ unmeasured
(sink share may shrink as ctx grows — or not; that is the
gate). Next gate if Jon wants it: engine `--kv f16khead32`
(or 128) with ppl/QA + greedy divergence vs f32/f16 and a
quiet paired decode bench [VM t1]; dispatch cost of a
two-segment K read is the speed unknown. Shipped engine
unchanged (`engine-v19-kvauto`, default f32).
