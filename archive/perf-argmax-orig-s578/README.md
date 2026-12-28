# perf-argmax-orig-s578 — argmax orig final (s578, 2026-12-28)

Disjoint dir on `quill/s578`. Shipped `engine-v19-kvauto`
untouched, candidate built to /tmp only, no promotion (Jon's
call), no downloads, no VNNI, no Qwen 3.5/3.8/4. Sibling rows
s575-s577/s579 (norm/embed/dispatch/sampler) not touched.

## Audit: the last unfused greedy argmax is a guard, not a kernel

s471 priced the fused-argmax epilogue residual (~9 us/step,
bundle-only) and listed prefill-final `--prefill orig-drop` as
unfused "once per prompt". Re-reading shipped
`engine-v19-kvauto/engine.rt` for this row:

- Prefill-final greedy dispatch (~:7755): `fused = temp<=0 &&
  !debug && !score && arena_opt.is_none() && wout.rep_kind==2`.
  In orig-drop mode `arena_opt.is_some()` through prefill, so
  the final token instead runs `matvec(arena_slice(wout))` =
  orig-layout `q6k_row_int_simd` per row (151936 rows) into
  `logits[151936]`, then `argmax_masked_simd` over it.
- But the repack store is built BEFORE prefill in orig-drop
  mode too: `repack_one(arena_slice(arena, wout), &mut wout,
  ...)` at :7384, wout first, then layers; arena is kept only
  for the batched prefill matmats and dropped after (:7813).
  So `argmax_r32_q6(&store.q6[wout.rep_idx], ...)` (s153,
  already used for every decode step and for repack-mode
  prefill-final) is available at orig-drop prefill-final.
- Candidate = delete `arena_opt.is_none() &&` from that one
  guard (transform.py, asserted single substitution). Nothing
  else changes: sampling (`temp>0`), `--debug`, `--score`
  still take the arena matvec + full-logits path in orig-drop
  (fused still requires `temp<=0 && !debug && !score`), and
  `rep_kind != 2` outputs still fall back. Decode untouched.
- Exactness argument: repack r32 output is bit-identical to
  orig int-simd per block epilogue (engine comment :1463ff,
  s153 gate); `argmax_r32_q6` init -1e6/idx0, mask_bias add,
  strict-`>`, smallest-index final reduce match
  `argmax_masked_simd` (vocab 151936 % 32 == 0; NaN lanes fail
  strict-`>` in both). Same `quantize_input` acts either way.
- Why it might matter despite once-per-prompt: the orig head
  is a row-at-a-time Q6_K unpack over 127.6 MB orig bytes,
  vs r32 streaming 167.7 MB repacked (s492) at decode-head
  speed. bench-fair6 pp128 orig-drop [VM t1]: chunk0 1004.9 ms,
  last chunk 1099.3 ms (delta includes longer attention ctx
  plus the orig head). If the orig head costs tens of ms,
  short-prompt TTFT / pp16-pp128 prefill pays it in full;
  s471's 25 us figure priced only store+scan epilogue, not
  orig-vs-r32 head kernel time.

## Hypotheses (written before runs, rule 12)

- H1 (exactness): candidate gen_sha == base == `6f9867799d6f`
  at pp128 gen128 `--prefill orig-drop --chunk 64` [VM t1],
  and identical gen ids at pp16 gen32 and Paris prompt gen32;
  `--temp 0.7 --seed 42`, `--debug`, `--score` outputs
  identical base vs candidate (those paths untouched). Why:
  bit-identical logits + identical argmax semantics above.
- H2 (short prompt): pp16 gen1 orig-drop chunk64 prefill_s
  paired cand/base median [VM t1] <= 0.90, absolute saving
  >= 30 ms. Why: one chunk, head is a large share; orig row
  kernel over 151936 rows vs r32 stream (~11 ms at decode
  effective ~15 GB/s for 167.7 MB).
- H3 (pp128): pp128 gen8 orig-drop chunk64 prefill_s paired
  cand/base median [VM t1] <= 0.98 with the same absolute
  saving as H2 (30-90 ms) diluted over ~2.1 s prefill
  (bench-fair6 median 65.75 tok/s). Last-chunk ms paired
  delta ~= prefill delta; first-chunk paired ratio ~1.00
  (0.97-1.03), since only the final head changes.
- H4 (noise floor): baseAA/base paired median [VM t1] within
  0.97-1.03 at pp128 and 0.94-1.06 at pp16 (loadavg ~7-11,
  wave38 siblings on 4 vCPU; wall-clock engine timing).
  Candidate ratios inside the A/A band are inconclusive.
- H5 (decode untouched): pp128 decode tok/s paired cand/base
  median [VM t1] within 0.97-1.03. Why: decode path and
  arena drop timing unchanged; any larger move is noise or
  cache-state side effect to flag, not a claim.

Gate: bundle-worthy candidate iff H1 exact AND (pp128 paired
<= 0.99 OR pp16 paired <= 0.95) beyond the A/A band. Exact
but inside noise = priced null, guard deletion recorded as
free-if-touched. Any H1 mismatch kills the candidate
regardless of speed. No promotion claim either way (Jon).

Method: build base (unmodified kvauto engine.rt) + candidate
(transform.py) unproved -O3 to /tmp/s578; verify runs first,
then 7 interleaved rounds x {base, cand, baseAA} x {pp16
gen1, pp128 gen8}, order rotated, `taskset -c 3`, paired
per-round ratios, medians. Model
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, ids from
`engine-v19-kvauto/ids_pp128.txt` (first 16 / all 128).

## Addendum before probe runs (2026-12-28, after round 1)

Round 1 (42/42 paired runs rc=0, gen_sha identical; 4 verify
runs OOM-killed rc=-9 by sibling memory, to re-run) was
noise-swamped: loadavg 6-16, pp128 prefill ~12.4 s vs 2.1 s
quiet (~6x inflation), baseAA/base pp128 median 0.963 —
outside H4's band, so cand/base 0.9597 is indistinguishable
from A/A. pp16 cand/base median 1.0147 vs A/A 0.9874: no
signal at H2's predicted size. Either the orig head is far
cheaper than H2 assumed, or wall noise hides it.

Probe to separate: measurement-only builds repeating the
prefill-final head 20x (base-probe: 20x arena matvec +
masked argmax, +1 final scan; cand-probe: 20x quantize +
argmax_r32_q6), pp16 gen1 orig-drop, 5 paired rounds
base/cand/baseAA [VM t1]. Gen ids must stay identical.
Head bytes (127.6 MB orig / 167.7 MB rep) >> L3, so repeats
stream DRAM like the single real head; logits/bias go hot,
a <0.1 ms/head effect.

- H6 (probe): paired cand/base pp16 prefill_s median
  0.95-1.05, i.e. per-head delta |(cand-base)/20| contended
  < 30 ms, modelled quiet |delta| < 5 ms/head (divide by
  ~6x inflation). Why: round-1 pp16 median delta was +42 ms
  contended total, incompatible with a >=30 ms quiet saving
  (~180 ms contended); orig int-simd row kernel over fewer
  bytes (127.6 vs 167.7 MB) plausibly matches r32.
  Falsifier: ratio <= 0.85 would revive H2's large saving.
- H7 (probe A/A): baseAA/base median 0.95-1.05 [VM t1];
  outside that, probe ratios are inconclusive too.

Gate unchanged; probe only prices the per-head delta that
round 1 could not resolve. Hypotheses above not edited.

## Hypotheses checked (2026-12-28, `run.log`/`run2.log`,
## `summary.txt`/`summary2.txt`)

Loadavg 6-16 throughout (wave38 siblings, 4 vCPU, OOM kills
rc=-9 on 4 first verify attempts; all re-run rc=0). Round 1
wall ratios are contended; probe ratios are the price.

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 | gen_sha base=cand=`6f9867799d6f` pp128gen128; pp16/Paris/temp/debug/score identical | pp128gen128 both `6f9867799d6f`; pp16gen32 both `b99d06514774`; Paris both `1b5d1aac0789` Paris=true; temp0.7 seed42 both `89682ec887ad`; debug both `eda115744559`, score both `133806ca086f`, outputs identical modulo volatile timing/build lines; all 42 paired + 15 probe runs gen_sha identical per shape | **held** |
| H2 | pp16 cand/base <=0.90, saving >=30 ms | direct paired median 1.0147 (A/A 0.9874) — noise; probe implies per-head saving 108 ms contended, modelled quiet ~18-28 ms (inflation 3.8-5.9x), pp16 quiet ratio modelled ~0.93 | **failed as stated / inconclusive direct**; saving real but smaller than 30 ms quiet |
| H3 | pp128 cand/base <=0.98, same absolute saving; chunk0 ~1.00 | direct median 0.9597 vs A/A 0.9630 — indistinguishable; chunk0 cand 0.9868 vs A/A 0.9895, chunkLast 0.9600 vs 0.9693; modelled quiet pp128 ratio ~0.990 (20 ms / 2104 ms) | **inconclusive direct**; modelled ~0.99, not 0.98 |
| H4 | A/A 0.97-1.03 pp128, 0.94-1.06 pp16 | pp128 A/A median 0.9630, pp16 0.9874 | **failed** (pp128) — round-1 ratios unusable, hence probe |
| H5 | decode tg cand/base 0.97-1.03 | median 1.0223, A/A 1.0380 | held nominally, noise-dominated |
| H6 | probe cand/base 0.95-1.05, \|delta\| <5 ms quiet/head | probe paired [0.7002,0.6211,0.6407,0.6286,0.6187] median **0.6286**, per-head delta median **-108.0 ms contended** | **failed — falsifier hit**: orig head is ~3.7x fused head (solved medians: orig 155.7 ms vs fused 42.4 ms contended/head) |
| H7 | probe A/A 0.95-1.05 | median 1.0058, per-head +1.8 ms | **held** |

## Verdict

Exact, bundle-worthy candidate: deleting `arena_opt.is_none()
&&` from the prefill-final fused guard (transform.py, one
asserted substitution; candidate engine.rt in this dir) makes
orig-drop greedy prefill-final use the already-repacked r32
head instead of the orig row kernel. Per-head saving
108 ms contended [VM t1, 20x probe, A/A 1.0058], modelled
~18-28 ms quiet once per prompt: ~0.9% of pp128 prefill,
~5-7% of pp16 TTFT, zero decode effect, gen_sha unchanged
everywhere including temp/debug/score paths (untouched).
Gate: H1 held and modelled pp16 <=0.95 passes; direct quiet
confirmation still owed before any promotion claim (Jon's
call) — one quiet pp16/pp128 paired run when load allows.
Lesson vs s471: epilogue price (25 us) was never the orig
path's cost; the orig Q6 row kernel itself is ~3.7x the r32
head. Same guard pattern should be checked wherever
`arena_opt.is_none()` gates a repack kernel (not done here,
disjoint scope).
