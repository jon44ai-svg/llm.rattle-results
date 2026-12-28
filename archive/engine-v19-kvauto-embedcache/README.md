# engine-v19-kvauto-embedcache — s576 embed cache bundle

Candidate only, disjoint dir on `quill/s576`; shipped
`engine-v19-kvauto` untouched, no promotion (Jon's call), no
downloads, no VNNI. This is the bundle-ready form of the s477
priced-null: LRU-64 dequantized f32 embedding rows (64 x h,
256 KiB at h=1024), shared prefill -> decode so the prompt
warms it, keyed on full token id, exact by construction
(cached bytes are the exact f32 row `embed_any` produced;
weights immutable after load, one emb tensor per process).
`embed_any` itself is unchanged; a wrapper scans 64 tags,
hit = copy row out, miss = `embed_any` + fill LRU slot.
Guard: cache only serves rows of the width it was built for
(`x.len() == h`); any other width bypasses to `embed_any`.
Counters printed as `embedcache hits=.. misses=..` so the
hit rate is measured in-engine, not modelled.

Why bundle it at all if s477 priced +0.005% decode: s477's
verdict was "take it free if embed_any is touched for another
reason; no own promotion/bench cycle". s576 makes that free
form real and exactness-proven so a future bundle promotion
can include it without a new correctness cycle. It does not
claim a speed promotion on its own.

## Hypotheses (written before runs, rule 12)

- H1 (exactness): pp128/gen128 gen_sha `6f9867799d6f`
  (shipped f32 pin) and Paris prompt answers Paris
  [VM t1]. Why: hit copies the exact f32 bytes a miss
  produced; tag is the full token id; eviction only
  overwrites a whole row + tag together.
- H2 (build): unproved -O3 build succeeds with exactly the
  one known simplify note (`attn_head_prefill_simd_f16`,
  as shipped). Why: wrapper is scalar Vec indexing, no new
  SIMD/proof surface.
- H3 (in-engine hit rate): pp128/gen128 counters match the
  s477 stream model exactly: prompt 96/128 hits (LRU-64
  0.750), decode inputs 57/127 hits (warm LRU-64 0.449),
  total 153 hits / 102 misses over 255 embed calls
  [VM t1]. Why: same ids, same LRU-64 policy, shared
  prefill->decode cache. Falsifier: any other count means
  the in-engine policy/call sequence differs from s477's
  model (e.g. an extra embed path), which must be explained
  before bundling.
- H4 (paired price): paired decode ratio candidate/shipped
  [VM t1] lands 0.99-1.01, i.e. null at measurable
  precision; expected true gain ~+0.005% (s477: 1.74 us of
  a 32.7 ms step), far below paired noise under wave load.
  Prefill ratio likewise 0.99-1.01 (expected +0.02%).
  A/A control spread will exceed the expected gain.
  Gate is therefore bundle-readiness, not speed: exact
  (H1) + counters as modelled (H3) + no paired regression
  beyond A/A spread. A paired ratio <0.99 beyond A/A would
  mean the 64-tag scan/copy in Rattle costs more than the
  dequant it saves and the bundle form must shrink
  (e.g. fewer slots) or drop.
- H5 (memory): cache adds 64*h*4 B = 256 KiB at h=1024
  plus tags/ages (<1 KiB); end RSS within noise of shipped
  [VM t1]. Why: one Vec<f32> of 65536 + two 64-entry Vecs.

- H6 (added 2026-12-28 before the micro run, after the
  in-engine paired wall runs proved load-bound: ship r0
  decode 1.42 tok/s at loadavg 15.8 vs ~30 quiet, user time
  ~8 s of 194 s wall): a CPU-time C micro replicating the
  wrapper (64-tag scan + age update + 4 KiB copy on hit;
  scan + cur dequant + evict scan + fill on miss, s477
  layout model) prices hit at 0.05-0.6 us and missfill
  within +0.6 us of cur [VM t1, CPU-time], i.e. scan
  overhead does not eat the s477 modelled 1.74 us/step
  saving. Exact memcmp vs cur incl. eviction. Why: tags/
  ages are 64-entry cache-resident arrays; scan is ~64
  scalar compares. Falsifier: hit >1 us or missfill
  >cur+1 us, which would shrink the bundle slot count.

## Hypotheses checked (2026-12-28)

Evidence: `build.log`, `run_cand1.txt` (candidate
pp128/gen128), `gates.txt` (Paris + paired attempt,
aborted), `micro.txt`/`micro2.txt` (bundle.c, 2 runs).
Loadavg 4.4-16.4 across runs [VM t1]; absolutes
steal-affected, exactness/counters/CPU-time micro are the
quotable results. First Paris attempt in orig-drop mode
OOM-killed rc=-9 at loadavg 16.4 (arena + wave memory);
rerun in repack mode passed — load path does not affect
embed numerics.

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 | gen_sha `6f9867799d6f`, Paris | candidate pp128/gen128 sha `6f9867799d6f` (128 ids); Paris rc=0, answer Paris, gen sha `1b5d1aac0789` n=10 (EOS) | held |
| H2 | build, 1 simplify note | 880,016 B, exactly `attn_head_prefill_simd_f16` note, 24.6 s wall | held |
| H3 | counters 153 hits / 102 misses | `embedcache hits=153 misses=102` exactly; Paris run 15/34 | held — in-engine policy/call sequence = s477 model |
| H4 | paired cand/ship 0.99-1.01 | paired wall aborted after ship r0 (decode 1.42 tok/s, wall 194 s, loadavg 15.8; candidate solo 1.50 tok/s at similar load) — steal dominates, ratio unmeasurable tonight | inconclusive; quiet paired still required before any bundle promotion, expected null (+0.005%) |
| H5 | +256 KiB RSS | candidate end RSS 513,648 KiB vs shipped r0 513,444 KiB (+204 KiB, within noise) | held |
| H6 | hit 0.05-0.6 us, missfill <=cur+0.6 us, exact | hit median 0.071/0.069 us, cur 4.754/4.192, missfill 5.061/4.519 (+0.31/+0.33 us), paired missfill/cur 1.082/1.061, A/A 1.000/0.994, exactness 400/400 memcmp both runs | held |

Recomputed expected saving with the real wrapper price:
0.449*(cur-hit) - 0.551*fill = 1.93/1.67 us/step
= ~0.005% of a 32.7 ms decode step [VM t1, modelled],
consistent with s477's 1.74 us. The 64-tag scan does not
eat the saving; it also does not create one worth a
promotion cycle.

## Verdict

**Bundle-ready, exact, priced null.** The free form s477
specified now exists as a candidate on shipped kvauto:
LRU-64, shared prefill->decode, counters proving the
modelled 153/102 hit/miss split in-engine, gen_sha and
Paris exact, +~0.2 MiB RSS. Include it only inside a
future bundle promotion that is already paying a quiet
paired bench + exactness cycle (that bench must include
the H4 paired ratio, still inconclusive under tonight's
load); do not promote it alone. No shipped-engine change,
no promotion claim. `check.py` is the quiet-rerun tool
(Paris + interleaved S C C S S C paired + counters).
