# perf-attn-online-s498 — fusion attn softmax online probe (s498, 2026-12-28)

Disjoint dir on `quill/s498`; shipped `engine-v19-kvauto` and
candidates untouched, no promotion (Jon's call), no downloads,
no foreign-C VNNI, no Qwen 3.5/3.8/4. Foreign-C micro spike only
(s474 precedent), mirroring shipped engine form.

## Question / audit

Shipped decode attn is `attn_decode_pair`
(`engine-v19-kvauto/engine.rt:2920`, f16 copy `:3559`): per KV
head, GQA pair (heads 2kv/2kv+1) shares each K/V load, in three
phases — (1) K dots -> scores[ctx] (+ running max), (2) scalar
exp -> probs[ctx] + denom, (3) weighted-V with fused divide
splat `probs[s]/denom`. Prefill pair (`:3324`) same 3 phases
per (t,kv).

Online softmax (flash-style) fuses the phases into one pass over
s: dot, exp vs running max, rescale accumulators when max
rises, accumulate V unnormalized, divide once at the end. It
removes the scores/probs round-trip (2*ctx f32 write + 2 reads
per head) and one pass over ctx, at costs: K and V streams
interleave (two prefetch streams vs one per phase), rescale of
16 vec accumulators (pair: o[8]+w[8]) on max updates, and —
structural — q[8]+r[8] and o[8]+w[8] are simultaneously live
(32 zmm = the whole AVX-512 register file before dot temps),
where shipped phases let q die before o is born.

Prior pricing (`perf-attention-next`, Rattle micro, HOT KV,
ctx128/512/2048): pair_online vs per-head 1.231/1.140/1.113
paired vs pair_fused 1.193/1.204/1.169 — online added nothing
over pair_fused, changed numerics (max_abs ~1e-7, rel_l2
3e-7..1.3e-6). Verdict then: NO-SHIP. Gaps this row closes,
per s474's lessons (cold KV changed pair ratios 1.17->1.3+;
f16/long-ctx is the `--kv auto` regime, cap>=4096):
(a) cold-KV rotating footprint (~64 MiB, engine streams
~372 MiB weights/token between layers); (b) ctx4096 f32 and
ctx4096/8192 f16, where scores/probs traffic and attn share
of decode are largest (s474: attn 64 ms/token ctx8192 f16
vs ~31 ms non-attn step) so any online gain is worth most;
(c) BLOCK-online (flash tiling, block 32/64: scores for a
block, one rescale per block) — never priced here; amortizes
rescale and keeps K/V streams block-local, the form that
could plausibly beat per-element online; (d) numerics vs
shipped at every config incl. adversarial scores (online is
not bit-identical by construction; error budget is the gate,
plus a late-max adversarial case where rescale fires at the
last s), CPU-time timing (s471/s474 lesson).

## Micro design (attn.c)

One layer-equivalent per iteration (nq16 nkv8 d128, scale
1/sqrt(128)), KV `[nkv][ctx][d]` as engine. Arms, all no-FMA
(`-ffp-contract=off`, explicit mul+add, `__m512` 16-lane =
engine `Simd<f32,16>` width, same 4-acc dot association and
8-acc V as engine; horizontal reduce tree is this micro's,
identical across arms):

- `pairfused` A: shipped 3-phase form (s474 arm, exact there).
- `online` B: per-element online; rescale o/w+denom by
  exp(old_mx-new_mx) only when a head's max rises; final
  vec divide by denom.
- `block32` C / `block64` D: block-online; per block, dots
  into 64-entry stack scores, block max, single rescale,
  exp, V accumulate; final divide.
- `pairfusedAA` E: A/A noise control (same fn as A).

f16 arms mirror with `_mm512_cvtph_ps` loads (exact, as
`kv16_load`). Cold-KV: rotating buffers ~64 MiB total per
config. Inputs q,k ~ U[-1.5,1.5], v ~ U[-0.5,0.5] (score std
~0.75, as perf-attention-next/s474). Configs: f32 ctx
128/512/2048/4096; f16 ctx 4096/8192. 15 rounds, arm order
rotated, paired per-round ratios (speed = t_A/t_arm),
`CLOCK_THREAD_CPUTIME_ID`, `taskset -c 3` [VM t1], 2 runs.
Numerics per config + ctx1/3/37 + adversarial (scores ~+-50,
large V) + late-max (K scaled so max score is at last s):
max_abs and rel_l2 of B/C/D vs A over 2048 outputs; A vs E
must be bit-identical.

Gate: online/block is an integration *candidate* only if
paired speedup vs A >= 1.05 at some config in BOTH runs
(attn-level; decode dilution: attn ~5% of step ctx128,
~35% ctx4096 f16, ~67% ctx8192 f16 per s474) AND
rel_l2 <= 1e-5, max_abs <= 1e-5 on normal inputs (well under
f16-KV rel_l2 2.5e-4 already shipped via auto). Below gate:
park with evidence, confirming/extending perf-attention-next
NO-SHIP to cold/long/f16 + block form. No promotion from
this row regardless (Jon's call); numerics-changing, so any
candidate still needs engine gen-id/QA gate.

## Hypotheses

Written and committed before any s498 build/run (Jon rule 12):

- H1 numerics [VM t1]: B/C/D not bit-identical to A (expected,
  rescale reorders); normal inputs max_abs <= 2e-6 and
  rel_l2 <= 3e-6 at every config (prior online rel_l2
  3e-7..1.3e-6 hot); adversarial/late-max max_abs <= 1e-4
  (large V scales abs error), no NaN/Inf. A vs E bit-identical.
  Why: same exp/divide ops, only rescale multiplications and
  accumulation order differ; error ~ ulps of partial sums.
- H2 online B/A paired speedup [VM t1]: ctx128 f32 0.92–1.02;
  ctx512 0.94–1.03; ctx2048 0.95–1.04; ctx4096 f32 0.95–1.05;
  ctx4096 f16 0.94–1.04; ctx8192 f16 0.95–1.05. Why: saves
  scores/probs traffic (~16 B/s/head vs KV 8 KiB/s/layer f32
  pair-shared — <1% of bytes) but pays 32-zmm live set
  (spill/reload q or o) + interleaved K/V streams + rescale
  branches; prior hot-KV online/pair_fused ~0.95–1.03.
  Cold KV does not change KV bytes (K and V each read once
  in both forms), unlike pair-share, so s474's cold uplift
  should NOT apply.
- H3 block C/D vs A [VM t1]: block32 and block64 paired
  speedup 0.97–1.06 at ctx>=512, block64 >= block32 - 0.01,
  and block >= online - 0.01 at ctx>=2048. Why: one rescale
  per block (vs per max-update, ~ln(ctx) expected updates
  but branch+exp each) and block-local K then V streams;
  still 32-zmm live set, so spill caps gain near parity.
- H4 ordering [VM t1]: A >= block64 >= block32 >= online
  within +-0.03 at ctx128 (exp/overhead share highest,
  scores cache-resident); at ctx8192 f16 spread widens,
  best variant within 0.95–1.06 of A. No variant reaches
  the 1.05-in-both-runs candidate gate at any config
  (point prediction: park, NO-SHIP extends).
- H5 absolutes [VM t1]: A ms/token (28x layer) ctx128 f32
  1.3–1.8 (s474: 1.51–1.53), ctx4096 f16 30–40 (s474
  33.6–34.8), ctx8192 f16 58–72 (s474 64.3–64.9); sibling
  contention may inflate medians, paired ratios are claim.
- H6 noise [VM t1]: E/A (AA) paired median 0.99–1.01 per
  config on CPU-time in at least one run; per-round range
  may exceed +-5% at loadavg ~5 (wave21 siblings). Variant
  medians inside AA deviation are inconclusive, not wins.

## Hypotheses checked

[VM t1] 2026-12-28, 2 runs x 15 rounds, CPU-time, loadavg 1m
3.60->1.47 across runs (wave21 siblings); paired medians
run1/run2, full data `run.txt`. A absolutes ms/token28:
ctx128 f32 1.649, ctx4096 f16 34.016, ctx8192 f16 67.415
(run1 medians).

Paired speedup vs A (pairfused), median run1/run2:

| config | online | block32 | block64 | AA ctrl |
|---|---:|---:|---:|---:|
| f32 ctx128 | 0.867/0.713 | 0.861/0.887 | 0.827/0.868 | 1.002/1.007 |
| f32 ctx512 | 0.808/0.757 | 0.924/0.937 | 0.889/0.897 | 1.017/0.993 |
| f32 ctx2048 | 0.760/0.726 | 0.901/0.876 | 0.839/0.855 | 1.008/1.023 |
| f32 ctx4096 | 0.849/0.857 | 0.896/0.891 | 0.865/0.867 | 1.027/1.010 |
| f16 ctx4096 | 0.734/0.738 | 0.914/0.938 | 0.861/0.917 | 1.008/1.008 |
| f16 ctx8192 | 0.733/0.732 | 0.963/0.930 | 0.906/0.850 | 1.009/0.984 |

Mechanism, asm (`objdump -d`, zmm stack store/load sites):
pairfused_f32 0/0, online_f32 64/28, block_f32 71/28
(f16 same pattern). The 32-zmm live set (q8+r8+o8+w8)
spills; shipped phases reuse the register file. Scores/probs
traffic saved is <1% of KV bytes and cannot pay for spill +
interleaved K/V streams. Numerics: 224 NUM lines, 0
nonfinite; A vs AA bit-identical 56/56. Normal inputs
max_abs <= 8.9e-8, rel_l2 <= 2.38e-6; adversarial
max_abs <= 1.91e-5 (rel_l2 <= 1.7e-7); late-max
max_abs <= 6.0e-7. Error budget was never the blocker.

| # | predicted [VM t1] | measured | verdict | changes |
|---|---|---|---|---|
| H1 | max_abs <=2e-6, rel_l2 <=3e-6 normal; adv <=1e-4; AA exact | 8.9e-8 / 2.38e-6; adv 1.91e-5; AA exact 56/56, 0 nonfinite | held | numerics fine if speed ever justified it |
| H2 | online/A 0.92–1.05 by config | 0.71–0.87, below band at every config both runs | failed (downward) | spill cost larger than priced; cold KV gives online no uplift, as reasoned |
| H3 | block/A 0.97–1.06, block64>=block32-0.01, block>=online-0.01 | block32 0.86–0.96, block64 0.83–0.92; block32 > block64 at 11/12 config-runs; block > online everywhere | failed (level+block-size ordering); block>online held | smaller block = less spill pressure / better stream locality; still loses |
| H4 | A>=b64>=b32>=online +-0.03 ctx128; best within 0.95–1.06 ctx8192f16; none hits 1.05 gate | A>b32>b64>online, spread 0.71–1.0; best ctx8192f16 block32 0.963/0.930; gate missed everywhere by >=0.09 | ordering partly failed (b32/b64 swap); gate prediction held | park |
| H5 | A ctx128 1.3–1.8, ctx4096f16 30–40, ctx8192f16 58–72 ms/token | 1.649 / 34.016 / 67.415 run1 | held | absolutes consistent with s474; micro mirrors shipped cost |
| H6 | AA median 0.99–1.01 at least one run/config | 0.984–1.027, inside 0.99–1.01 in 5/12, within +-0.027 all | partly held | variant losses (0.71–0.96) >> AA deviation; verdict stands |

## Verdict: PARKED, gate not met — online softmax NO-SHIP extended

Per-element online is 0.71–0.87x and block-online
0.83–0.96x shipped pairfused attn [VM t1] at every config
f32 ctx128–4096 and f16 ctx4096/8192, cold KV, both runs —
worse than perf-attention-next's hot-KV read, and block
tiling (never priced before) does not rescue it; block32
beats block64. Root cause is register-file arithmetic, not
softmax math: fusion keeps q+r+o+w = 32 zmm live and spills
(64–71 zmm stack stores vs 0 shipped), while the traffic it
saves (scores/probs) is <1% of KV bytes. Numerics would
have passed (rel_l2 <=2.4e-6 normal). Do not integrate
online/block attn in decode; by the same live-set argument
prefill pair (q+o per head pair, plus chunk buffers) has no
reason to differ — not separately measured, do not spend a
row on it without a register-blocking idea (e.g. d-split
heads, or single-head online giving up pair-share, which
s474 priced at 1.24–1.58x — that trade is already dead).
Long-ctx decode gains must cut KV bytes/flops (quant below
f16, sparse/window), as s474 concluded. Evidence: `attn.c`,
`run.sh`, `run.txt` (224 numerics lines, paired tables).
