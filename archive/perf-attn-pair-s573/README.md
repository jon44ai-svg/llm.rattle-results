# perf-attn-pair-s573 — attn pair ctx1024, exact (s573, 2026-12-28)

Foreign-C micro spike + audit only; shipped
`engine-v19-kvauto` and candidates untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s573`. No downloads, no VNNI, no Qwen 3.5/3.8/4.

## Why ctx1024

s474 (`perf-attn-pair-s474/`) priced shipped
`attn_decode_pair`/`attn_decode_pair_f16` vs per-head at
f32 ctx 32/128/512/2048/4096 and f16 ctx 2048/4096/8192
[VM t1, CPU-time, cold-KV 64 MiB rotating]: pairfused/
perhead 1.24–1.58, exact everywhere, keep dispatch at all
ctx/dtypes. ctx1024 is the unmeasured point between the
512 and 2048 anchors, and it is a realistic decode length
(default `--kv f32`; `--kv auto` only switches to f16 at
cap >= 4096, so ctx1024 normally runs the f32 pair).
This row fills exactly that point, f32 + f16 (f16 =
`--kv f16` opt-in price at 1024), same micro, same method:
one layer-equivalent (nq16 nkv8 d128), arms perhead /
pairshare / pairfused (shipped form) / pairfusedAA (A/A),
`__m512` 16-lane, no FMA, 15 rounds rotated, paired
per-round ratios, `CLOCK_THREAD_CPUTIME_ID`, `taskset -c 3`
[VM t1], 3 runs. Exactness: memcmp 2048 outputs per config
plus ctx 1/3/37/1023 both dtypes, scalar_dot pair, and
adversarial fills (ctx1023 added: odd ctx adjacent to the
measured point).

## Hypotheses (written before runs, rule 12)

- H1 exactness [VM t1]: pairshare and pairfused
  bit-identical to perhead at ctx1024 f32+f16, ctx
  1/3/37/1023 both dtypes (norm+adv), and scalar_dot
  pair. Why: identical per-head op order (s474 H1 held
  46/46 x2); ctx1024 changes only loop trip count.
- H2 f32 pairfused/perhead paired median [VM t1]:
  1.36–1.50. Why: log-interpolation of s474 anchors
  ctx512 1.33–1.38 and ctx2048 1.47–1.48; KV traffic
  share grows with ctx, exp/flops common.
- H3 f16 [VM t1]: pairfused/perhead at ctx1024 f16
  1.28–1.42 (s474 f16 ctx2048 1.32–1.38, halved traffic
  saving vs f32 partly offset by halved converts);
  f16 pairfused absolute 1.25–1.45x faster than f32
  pairfused at ctx1024 (s474 ctx2048: 1.32–1.43x).
- H4 absolute attn cost [VM t1]: pairfused f32 ctx1024
  10.5–12.5 ms/token (28 layers; linear interp of s474
  ctx512 5.66–6.04 and ctx2048 21.4–23.2), f16
  7.5–9.0 ms/token. Against ~31 ms non-attn decode step
  (bench-fair6 [VM t1]), attn is ~25–30% of the step at
  ctx1024 f32 — pair-share there is worth roughly
  (ratio-1) x attn ≈ 4–5 ms/token vs per-head, i.e.
  ~10% of step, not only a long-ctx effect. (C-micro
  codegen caveat from s474 applies; no engine decode
  claim from this alone.)
- H5 fused-divide split [VM t1]: pairfused/pairshare
  paired median 0.99–1.03 at ctx1024 both dtypes
  (s474 H5 held at 15/16 config-runs).
- H6 noise floor [VM t1]: AA/pairfused paired median
  0.99–1.01 per config on CPU-time; sibling load was
  ~10 (4 cores) at write time, so per-round ranges may
  be wide and AA medians may exit the band as in s474
  H6 — pair effect must exceed AA deviation to count.

Gate: no integration claim (already shipped). Verdict
sought: confirm no crossover/threshold at ctx1024
(pairfused/perhead median >= 0.98 both dtypes keeps
s474's keep-dispatch verdict), and price f16-at-1024
attn saving as evidence for/against ever lowering the
`--kv auto` cap threshold (quality/RSS gates are
separate rows; no threshold change here). Exactness
failure = bug candidate, reported, not tuned around.

## Hypotheses checked (2026-12-28, `run.txt`+`run2.txt`, 6 runs x 15 rounds)

Loadavg 11–16 (4 cores, wave37 siblings) throughout:
CPU-time excludes descheduling but not shared-L3/BW
contention, so absolutes drift run to run (f32 pairfused
9.70–12.85 ms/token) while paired medians are stable.
Quoted: median of the 6 per-run paired medians, range
across runs.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | bit-identical ctx1024 f32+f16, 1/3/37/1023 norm+adv, scalar_dot | 264/264 EXACT PASS (44/run x6), EXACT_FAILS 0 every run | held |
| H2 | f32 pairfused/perhead 1.36–1.50 | 1.388 median-of-medians, runs 1.367–1.439 | held |
| H3 | f16 pair 1.28–1.42; f16 pair abs 1.25–1.45x f32 | 1.339, runs 1.252–1.377 (1 run below band); abs speedup per-run 1.18–1.61, median 1.40 | held on medians; abs ratio noisy because f32/f16 configs run sequentially under changing contention |
| H4 | pairfused f32 10.5–12.5, f16 7.5–9.0 ms/token | f32 11.65 median-of-medians (runs 9.70–12.85); f16 8.26 (8.00–8.77) | held on medians |
| H5 | pairfused/pairshare 0.99–1.03 | f32 1.023 (0.954–1.032), f16 1.014 (1.001–1.043) | held on medians, 3/12 config-runs outside |
| H6 | AA median 0.99–1.01 | f32 0.997 (0.991–1.017), f16 1.003 (0.965–1.049) | held on medians; pair effect 1.34–1.39 >> AA deviation |

## Verdict

ctx1024 sits exactly on the s474 curve: pairfused/
perhead **1.388 f32 / 1.339 f16** paired [VM t1],
bit-identical incl. odd ctx1023 adversarial — **keep
pair dispatch, no threshold/crossover at 1024**, s474
verdict now covers 32–8192 with no gap. Attn pairfused
at ctx1024 is 11.65 ms/token f32 / 8.26 f16
(median-of-medians, contention-drifted absolutes) vs
~31 ms non-attn step: ~27% of the decode step f32,
~21% f16. Pair-share vs per-head saves ~4.7 ms/token
f32 at 1024 (~11% of step, C-micro caveat), and
f16-vs-f32 pair saves ~3.4 ms/token attn (~8% of step)
at ctx1024 — material evidence if Jon ever revisits
the `--kv auto` cap>=4096 threshold, but quality/RSS
gates are separate and no threshold change is made or
claimed here. Fused divide remains ~1–2% of attn over
share alone. No engine change, no promotion claim.
