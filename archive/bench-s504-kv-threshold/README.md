# bench-s504-kv-threshold — KV auto threshold reprice (s504, 2026-12-28)

Question: shipped `--kv auto` (engine-v19-kvauto, s314) resolves
f16 iff `cap >= T=4096`, default f32. Is 4096 the right price?
Existing evidence: cap256 quiet f16 paired pp 0.928–0.941 /
dec 0.954–0.960 [VM t1] (s296/s332, bench-quiet) — f16 loses
short. ctx2048 f16 pp direction positive all rounds, dec
median 1.072 untrusted (s149, contended); ctx4096 single
contended pair pp 1.221 / dec 1.149 (s231). Memory saving is
exact: 229,376 -> 114,688 B/token, i.e. -112 MiB at cap1024,
-224 MiB at cap2048. Quality gate s188: no measurable ppl/QA
degradation (small sample), greedy trajectories diverge.
Nothing measured between cap256 and cap2048 — that gap is
where the crossover, hence the honest T, lives.

Method: same shipped binary both arms (`/tmp/bench6/
engine_v19kvauto`, 870,416 B, sha256 `c2a52b298823…00a0e`,
size+sha match bench-longgen's verified shipped binary; no
rebuild, no engine change, no promotion in this row).
`--kv f32` vs `--kv f16`, caps 512/1024/2048 as
pp=cap-64 + gen64, prompt = `engine-v19-kvauto/ids_pp128.txt`
repeated/truncated, `--chunk 128`, greedy, fresh process,
`taskset -c 3` [VM t1], 2 paired rounds per cap, order AB
then BA. Paired same-round f16/f32 ratios are the claim;
absolutes labelled with loadavg (sibling waves running).
Memguard: f32 arm waits (<=600 s) for MemAvailable >=
expected RSS + 250 MB before starting; a cap that cannot be
admitted is reported as no-run, not faked. gen_sha reported,
not gated (f16 rounding may flip argmax/EOS; gen_n recorded
so a truncated decode sample is visible).

## Hypotheses

Written before any s504 run [VM t1]:

- H1 cap512: paired f16/f32 pp 0.92–1.00 and dec 0.93–1.00
  (f16 still loses or ties). Why: cap256 quiet pp ~0.93 /
  dec ~0.96; KV traffic at mean prefill ctx ~224 is still a
  minority share vs matmat, conversion cost not yet repaid.
- H2 cap1024: paired pp 0.98–1.10, dec 0.96–1.05 — crossover
  zone. Why: KV bytes halved on ~half the prefill attention
  traffic at mean ctx ~480; decode KV read ~112 MiB/step f32
  vs ~390 MB weights, saving ~56 MiB/step against conversion.
- H3 cap2048: paired pp >= 1.05, dec >= 0.98. Why: s149
  ctx2048 pp positive in all 3 contended rounds, dec median
  1.072; s231 ctx4096 pp 1.221/dec 1.149 direction.
- H4 memory: RSS f16-f32 ~= -56/-112/-224 MiB at
  cap512/1024/2048 (114,688 B/token saved), within allocator
  granularity, wherever KV pages are touched (prefill
  touches all pp positions, so this should hold even if
  gen EOS-truncates).
- H5 contention: loadavg1 > 2 for most runs (8.76 at writing),
  absolutes steal-affected and unquotable; paired ratios
  spread >= +/-5% between the 2 rounds at some cap. If a
  cap's 2 paired ratios straddle 1.0 widely, that cap is
  inconclusive, not averaged into a claim.
- Decision rule (pre-registered): recommend lowering T to
  the smallest measured cap whose paired pp AND dec medians
  are both >= 1.00 with neither round below 0.97; if only
  cap2048 qualifies, T=2048; if none qualifies cleanly, keep
  T=4096 and say the crossover is unproven below it. Any T
  change itself is Jon's promotion call — this row only
  reprices, it does not ship a new threshold.

## Run 1 aborted (design failure, evidence kept)

cap512 r1 f32: pp 5.64 tok/s [VM t1] at loadavg1 8.55–9.07
(~11x steal vs quiet ~65), gen_n=2 (repeated-ids prompt
EOS-stops immediately, so the gen64 decode sample is void),
wall 91.4 s for one arm. Extrapolated cap2048 arm ~400 s;
12-arm design is prohibitive under this load and its decode
arm was never going to measure anything. Killed during
cap512 r1 f16 (`bench-run1-aborted.txt`,
`run_cap512_f32_1.txt`, `run_cap512_f16_1-killed.txt`).
H1–H5 above are NOT checked by run 1; the design below
replaces the measurement, same question and decision rule.

## Rerun hypotheses (run 2, before run)

Design: raw enumeration prompt `1\n2\n...\n500\n`
(prompt_len ~1892 expected), gen128 sustained counting
(bench-longgen run2 proved no EOS), `--prefill repack
--chunk 128`, one run per arm `--kv f32` then `--kv f16`,
same shipped binary, `taskset -c 3` [VM t1]. The engine log
gives per-chunk prefill ms (128-tok chunks, ctx 0→~1892)
and per-step decode ms at ctx ~1892–2020, so one pair of
runs prices prefill vs ctx in 256-ctx buckets and decode
at cap~2020. Memguard: f32 waits <=600 s for MemAvailable
>= 1.15 GB (repack ~455 MB + f32 KV ~442 MiB), f16 >=
0.90 GB. Loadavg1 6.53 at writing: absolutes steal-affected,
bucket ratios are the claim, and a load regime change
between arms can still bias them — flagged, not hidden.

- R1 prefill crossover [VM t1]: f32/f16 ms-per-token ratio
  (median per 256-ctx bucket) <= 1.00 for ctx < 512 (f16
  loses/ties short, per cap256 quiet pp 0.928–0.941) and
  >= 1.05 for ctx >= 1536 (s149 ctx2048 pp positive all
  rounds). Crossover bucket is the prefill price of T.
- R2 decode at cap~2020 [VM t1]: median step-ms ratio
  f32/f16 in 0.95–1.10. Why: short-ctx f16 dec 0.954–0.960
  (conversion cost) vs halved KV read at ctx~1950
  (~437 MiB/step f32); s149 ctx2048 dec median 1.072
  untrusted, s432 f16 slope 22.6 us/ctx-token warns f16
  decode may not win even here. Below 0.95 would mean
  decode never repays conversion — T then rests on
  prefill+memory only.
- R3 sustained + identity [VM t1]: gen_n=128 both arms,
  no EOS; gen_sha may differ (f16 argmax flips allowed,
  reported). prompt_len identical both arms.
- R4 memory [VM t1]: peak HWM f16-f32 ~= -221 MiB
  (114,688 B/token x cap~2020), within allocator slack.
- R5 contention [VM t1]: loadavg1 stays > 2; if either
  arm's chunk ms/token is non-monotonic in ctx by >30%
  between adjacent buckets, load regime changed mid-arm
  and bucket ratios at/after that point are inconclusive.

Analysis amendment (written during f32 arm, before any f16
data exists): loadavg1 fell 7.23 -> 5.18 during f32 prefill,
so the later f16 arm may run under less steal, biasing raw
bucket ratios toward f16. Report both raw f32/f16 bucket
ratios AND steal-normalized ratios: bucket ratio divided by
the ctx[0,256) bucket ratio (matmat-dominated, KV traffic
negligible there, so that bucket prices arm-level steal +
short-ctx f16 conversion). R1 is judged on normalized
ratios; raw ratios are shown for transparency. Decode R2
has no in-arm short-ctx baseline, so it stays raw and is
labelled load-biased if loadavg differs between arms.

## Run 3 hypotheses (before run, cap~996 pair)

Loadavg1 fell to 2.71 after run 2 (siblings draining), so
one shorter pair is affordable: enum 1..260 (prompt_len
~932 expected) + gen64, cap ~996, same binary/mode/chunk
[VM t1]. Order f16 FIRST, f32 second: with load falling,
the second arm is advantaged, so this biases AGAINST f16 —
a pass is conservative evidence for lowering T, a fail is
weak evidence (could be steal noise).

- R6 cap~996 [VM t1]: f16/f32 prefill tok/s ratio and
  decode tok/s ratio both >= 0.97 despite order bias.
  Why: run-2 normalized prefill buckets crossed ~ctx768;
  decode at ctx~964 is the open question (short-ctx 0.954).
  Pass => T=1024 becomes a credible candidate for a quiet
  confirmation; fail => keep T=4096, crossover unproven.
- R7 [VM t1]: gen_n=64 both, prompt_len identical, HWM
  delta ~= -111 MiB (114,688 B/token x cap~996).

## Hypotheses checked (runs 2+3) [VM t1]

Run 2 (enum500, prompt_len 1892, gen128, cap2020): f32
wall 393.5 s, pp 5.34 / dec 4.78 tok/s, loadavg1 7.23 ->
5.32; f16 wall 259.0 s, pp 8.05 / dec 6.57, loadavg1
5.32 -> 3.06. Absolutes ~8-12x steal, unquotable.
Run 3 (enum260, prompt_len 932, gen64, cap996, f16 first):
f16 pp 14.14 / dec 4.54, loadavg1 2.65 -> 4.18; f32
pp 4.00 / dec 4.65, loadavg1 4.18 -> 3.35 with a severe
mid-prefill steal spike (chunk ms/token 70 -> 266 -> 371
-> 278 by bucket). Raw logs `bench2.txt`/`bench3.txt`,
`run2_enum500_*.txt`, `run3_enum260_*.txt`.

| # | predicted [VM t1] | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1-H5 (run1 design) | cap512/1024/2048 paired pp/dec | run1 aborted, gen EOS at 2, pp 5.64 at load 8.5-9.1 | inconclusive, design replaced | repeated-ids prompt cannot price decode; sustained prompt required |
| R1 prefill crossover | normalized f32/f16 <=1.00 ctx<512, >=1.05 ctx>=1536 | normalized buckets ctx0/256/512/768/1024/1280/1536/1792: 1.000/0.925/0.928/1.073/1.252/1.054/0.723/1.028 (raw 1.524/1.409/1.414/1.636/1.908/1.606/1.102/1.567) | inconclusive | shape hints crossover ~ctx768-1024, but bucket 1536 collapses (f32 load cleared mid-arm) and R5 triggers; no clean price |
| R2 decode cap~2020 | step ratio f32/f16 0.95-1.10 | raw 1.245 (184.5 vs 148.2 ms median), but f16 arm ran under falling load; steal-normalized 0.817; f32 step quartiles fell 250->171 ms within-arm as load cleared | inconclusive, warning sign | cannot claim f16 decode win at cap2020; normalized hint says conversion may still not repay on decode |
| R3 sustained/identity | gen_n=128 both, same prompt_len | gen_n=128 both, prompt_len 1892 both, gen_sha identical `55ca87d2f152` both arms | held | enumeration counting is f16-trajectory-stable here |
| R4 memory cap2020 | HWM delta ~-221 MiB | -226,192 KiB vs formula -226,240 KiB (48 KiB off) | held, exact | memory price of T is exact at any cap: -112 KiB/token |
| R5 contention | load>2, >30% adjacent-bucket jump => inconclusive after | loadavg1 7.23->3.06 run2; f16 bucket jump +36% ctx0->256, f32 -30% ctx1280->1536; run3 f32 bucket x3.8 jump | held (triggered) | speed ratios from both runs are regime-contaminated, per predeclared rule |
| R6 cap~996 pair | f16/f32 pp and dec >=0.97 | pp ratio 3.54 (void: f32 mid-arm steal spike, not an f16 win); dec ratio 0.976 (4.54 vs 4.65 tok/s; step median f16 214.5 vs f32 210.0 ms) | failed/inconclusive | decode at ctx~964 still ~2% f16-slower in this pair despite f32's worse prefill load; pp unpriced |
| R7 cap996 memory | gen64 both, HWM ~-111 MiB | gen_n=64 both, prompt_len 932 both, gen_sha identical `f922698a52bc`, HWM delta -107,832 KiB vs formula -111,552 KiB | held | exact within allocator slack |

## Verdict: keep T=4096; crossover below it unproven

Per the pre-registered decision rule, no measured cap
qualifies cleanly (pp AND dec >= 1.00, no round < 0.97),
so **T stays 4096** — this row reprices, it does not move
the threshold, and any move remains Jon's call.

What the reprice actually established:
- Memory is the only exact term: -112 KiB/token of cap
  (-108 MiB at cap996, -221 MiB at cap2020, -448 MiB at
  cap4096), HWM-verified to <4 MiB at both caps [VM t1].
  At T=4096 auto already captures the case where f32 KV
  (896 MiB) threatens OOM; lowering T buys memory at caps
  where f32 already fits comfortably on this VM.
- Prefill: normalized bucket shape (0.93 at ctx256-768,
  1.07-1.25 at ctx768-1536) is consistent with a prefill
  crossover around ctx ~768-1024, matching s149's ctx2048
  pp-positive direction — but R5 regime contamination
  means this is a candidate, not a price.
- Decode: no evidence f16 decode wins at cap996 (0.976)
  or cap2020 (raw 1.245 fully explained by falling load;
  normalized 0.817). Combined with quiet cap256 dec
  0.954-0.960, decode-heavy workloads (small prompt, long
  gen — cap reached via gen) may lose from lowering T
  even where prefill-heavy ones win. Cap alone cannot
  distinguish those; that is an argument for keeping T
  high, or for a future prompt_len-aware rule, not for a
  blind lower T.
- Numerics cost of lowering T is real but bounded: s188
  quality gate passed gross damage; here gen_sha was
  identical f32/f16 on both enumeration workloads.

Next experiment that could actually move T (quiet only):
paired AB/BA enum500 (cap2020) + enum260 (cap996) at
loadavg1 < 1.5 sustained, >=2 rounds each, same binary;
candidate T=1024 if cap996 pp+dec both >=1.00, else
T=2048 if only cap2020 qualifies. Do not rerun inside a
parallel wave — three s504 attempts plus s420's six
ctx4096 attempts all died on the same contention.
