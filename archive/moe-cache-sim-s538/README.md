# MoE expert cache sim, expanded (s538)

Row s538 "MoE expert cache sim expand" (group Refill 2026-12-28: moe).
Disjoint dir `moe-cache-sim-s538/` only; no kanban/STATUS/shipped-engine
edits from this worker, no download, no VNNI, no promotion.

## Why / what this expands

s443 (`docs/design/qwen4-expert-shelf/`) was arithmetic only: it assumed
hit rate = cache fraction `f` under uniform routing and stated that any
skew/locality gives hit > f, with the actual hit(f) curve deferred to
gate G2 (a real routing trace, needs an authorised Qwen4 GGUF — still
gated, Jon hard gate overnight 2026-12-28). s113 proved routing +
expert dispatch exact on synthetic data. Neither simulated a cache.

This row builds the missing piece that does not need the download: a
trace-driven cache simulator over **synthetic** routing traces, so that
(a) the policy choices s443 asserted (LFU+aging, second-touch admission,
per-layer quota, count-not-admit prefill, persisted-profile warm start)
are tested against LRU / static-top-f / Belady-OPT baselines instead of
asserted, and (b) when a real trace exists (G2), it can be dropped into
the same harness and read off against these synthetic reference curves.
Synthetic hit rates are NOT Qwen4 predictions; they map "if routing
looks like X, hit(f) and the disk-bound tok/s ceiling look like Y".

## Setup (fixed before running)

- Scenario A geometry from s443: L=48 layers, E=128 experts/layer,
  k=8 top-k, expert 2.65 MB at Q4_K, routed traffic 1.02 GB/token,
  pool 16.3 GB. Cache fractions f in {0.10, 0.20, 0.31, 0.55, 0.75}
  (0.31 = phone ~5 GB cache, 0.55 = PC ~9 GB cache, per s443 budgets);
  slots/layer C = round(f*E).
- Sim simulates 16 layers x 4000 decode tokens (hit rate is layer-count
  invariant under iid layers; miss GB/token scales with L=48 in the
  translation table). First 1000 tokens are warmup, excluded from hit
  rates unless a hypothesis is about cold/warm start. Fixed seeds;
  rerun must reproduce identical numbers (exactness gate).
- Synthetic routing traces (per layer, popularity permuted per layer,
  top-k sampled without replacement via Gumbel-top-k on log-popularity):
  1. `uniform` — iid uniform (s443 worst case).
  2. `zipf0.5`, `zipf1.0` — iid static popularity skew, Zipf exponent s.
  3. `temporal` — Zipf 0.5 base, but each token copies the previous
     token's routed set per layer with per-expert probability rho=0.5
     (topic locality / reuse at gap 1), remainder resampled.
  4. `hetero` — half the layers Zipf 1.0, half uniform (tests quota).
- Policies, all per-layer quota C unless stated: `lru`, `lfu`
  (counters halved every 512 tokens/layer — aging), `lfu-admit2`
  (LFU + admit only on 2nd touch in session, s443 admission rule),
  `static` (preload true-popularity top-C, never evict — profile
  oracle), `opt` (Belady farthest-next-use — offline upper bound, not
  implementable online). Plus `lru-global` / `lfu-global` (one pool of
  16*C slots across layers) for the quota question.
- Side experiments: prefill pollution (one B=512 prefill chunk touching
  ~all experts, admit-all vs count-not-admit, then 500 decode tokens);
  warm start (profile from tokens 0-1999 preloads top-C, hit over
  tokens 2000-2499 vs cold cache over the same window shape).
- Translation: miss GB/token = (1-hit)*1.02; disk ceiling tok/s =
  BW_disk / miss GB at 1.0 GB/s (phone UFS assumed) and 2.5 GB/s (PC
  NVMe assumed), capped by s443 DRAM ceilings (PC 14.8, phone 7.1
  tok/s at assumed effective DRAM BW). All bandwidths are s443
  assumptions, not measurements; the sim measures only hit rates.
- Exactness gates (asserted in sim, run fails loudly): hits+misses =
  accesses; resident count never exceeds capacity; OPT hit >= every
  online policy on the same trace/capacity (Belady optimality);
  deterministic rerun hash identical; static policy on uniform trace
  hits within 0.02 of f (analytic expectation C/E).

## Hypotheses

Written and committed before the sim ran (CLAUDE rule 12). Hit rates are
steady-state (post-warmup) unless stated. Each is falsifiable against
`results.txt`.

- H1 (uniform = f, OPT is not): on `uniform`, lru/lfu/lfu-admit2/static
  all hit within 0.02 of f at f=0.31 and f=0.55 — no online policy
  beats chance without locality, confirming s443's worst case. But
  `opt` hits at least 0.10 above f at f=0.31: Belady exploits future
  reuse gaps even under iid uniform, so the OPT-online gap measures
  the value of perfect prefetch prediction, and it is large.
- H2 (skew is the whole game): on `zipf1.0`, static top-C hit is
  ~0.79 at f=0.31 and ~0.89 at f=0.55 (analytic: H_C/H_128 for Zipf
  s=1), i.e. hit >> f. lfu lands within 0.03 of static at both f
  (it learns the popularity ranking); lru trails lfu by >= 0.05 at
  f=0.31 (recency is the wrong signal under static skew).
- H3 (temporal locality rescues LRU): on `temporal` (rho=0.5 copy),
  lru hit at f=0.31 is >= 0.60 and within 0.03 of lfu — when reuse is
  at gap 1, recency and frequency agree, and s443's "pure LRU is
  wrong" only bites under skew-without-locality or topic drift.
  lfu-admit2 trails lfu by <= 0.02 here (admission delay costs little
  when hot experts retouch immediately).
- H4 (admission pays at prefill, costs ~nothing steady-state): after
  a B=512 prefill chunk, admit-all drops decode hit over the next 500
  tokens by >= 0.10 vs count-not-admit at f=0.31 on `zipf1.0`
  (prefill touches ~all 128 experts/layer and flushes the hot set).
  In steady state (no prefill), lfu-admit2 is within 0.02 of lfu on
  `zipf1.0` at f=0.31 — second-touch admission is cheap insurance.
- H5 (quota cost): on iid identical layers (`zipf1.0`), global pool
  beats per-layer quota by < 0.02 hit at f=0.31 (quota is nearly free
  when layers are homogeneous, and buys isolation). On `hetero`
  (half Zipf-1.0, half uniform layers), global beats quota by
  >= 0.03: quota wastes slots pinning uniform layers at hit=f while
  skewed layers starve. If H5-hetero holds, s443's fixed per-layer
  quota should become a floor + shared surplus pool.
- H6 (warm start): profile-preloaded cache hit over its first 500
  tokens is within 0.03 of steady-state lfu hit on `zipf1.0` f=0.31,
  while cold-start hit over its first 500 tokens trails steady state
  by >= 0.10. Persisted profile (s443) removes the cold-start tax.
- H7 (tok/s translation — viability hinges on skew, not policy): at
  PC f=0.55 / 2.5 GB/s, `zipf1.0` lfu miss traffic implies a disk
  ceiling above the 14.8 tok/s PC DRAM cap (disk not binding), while
  `uniform` stays disk-bound at ~5.5 tok/s (s443 H3 number). At phone
  f=0.31 / 1.0 GB/s, `zipf1.0` lfu gives >= 4 tok/s disk ceiling vs
  ~1.4 tok/s uniform (s443 H4). Policy choice (lru vs lfu) moves
  tok/s by less than trace shape (uniform vs zipf1.0) does — so G2's
  routing trace, not policy tuning, is the decision-critical
  measurement.

## Results

Run: `python3 sim.py > results.txt` (69 s [VM], numpy 1.26.4) and
`python3 probe2.py > probe2-results.txt` (18 s). All exactness gates
pass: determinism hash, hits+misses=accesses (384,000 eval
accesses/trace), capacity never exceeded, OPT >= every online policy
on every trace/f, static-on-uniform within 0.02 of C/E.

Steady-state hit rate, headline cells (full tables in `results.txt`):

| trace | f | lru | lfu | lfu-admit2 | static | opt |
|---|---|---|---|---|---|---|
| uniform | 0.31 | 0.2924 | 0.3037 | 0.3037 | 0.3125 | 0.6387 |
| uniform | 0.55 | 0.5325 | 0.5398 | 0.5398 | 0.5471 | 0.8190 |
| zipf0.5 | 0.31 | 0.3813 | 0.5091 | 0.5091 | 0.5200 | 0.6926 |
| zipf1.0 | 0.31 | 0.6290 | 0.7368 | 0.7368 | 0.7432 | 0.8178 |
| zipf1.0 | 0.55 | 0.8071 | 0.8607 | 0.8607 | 0.8660 | 0.9221 |
| temporal | 0.31 | 0.6884 | 0.5173 | 0.5173 | 0.5156 | 0.8403 |
| temporal | 0.55 | 0.8119 | 0.7306 | 0.7306 | 0.7118 | 0.9254 |
| hetero | 0.31 | 0.4609 | 0.5191 | 0.5191 | 0.5282 | 0.7284 |
| hetero | 0.55 | 0.6705 | 0.6998 | 0.6998 | 0.7070 | 0.8705 |

Key findings beyond the headline cells:

1. **lfu-admit2 is identical to lfu in every steady-state cell.**
   Session-count second-touch admission never binds after warmup:
   every expert passes 2 touches within the first ~1000 tokens, so
   admission is permanently open. s443's admission rule as stated is
   a no-op; it needs a windowed/decaying ghost count to mean anything.
2. **OPT gap is enormous under uniform** (0.639 vs ~0.30 online at
   f=0.31) and still large under zipf1.0 (0.818 vs 0.737). Perfect
   next-use knowledge is worth more than any policy choice; even a
   weak reuse predictor (prefetch) has a large ceiling to chase.
   This upgrades s443's "speculation optional v2" — if G2 shows
   routing is near-uniform, prediction/prefetch is the *only* lever
   above hit=f, and its ceiling is ~2x the online hit rate.
3. **Top-k-without-replacement flattens skew.** Static hit on zipf1.0
   f=0.31 is 0.7432, not the 0.7875 analytic Zipf mass: sampling
   k=8 distinct experts compresses inclusion probabilities toward
   uniform. Any G2 analysis must use measured inclusion frequencies,
   not router softmax probabilities, to predict hit(f).
4. **Prefill pollution is a non-event at 500-token averaging** for
   both LFU (0.7392 admit-all vs 0.7391 count-not-admit) and LRU
   (probe2: 0.6319 vs 0.6320), even though B=512 touches 127.9/128
   experts/layer. LFU counters protect the hot set; LRU re-warms in
   ~tens of tokens, invisible over 500. Pollution cost, if any, is a
   first-~50-tokens transient, not a steady-state tax.
5. **Cold start is cheap.** Cold LFU hits 0.7176 over its first 500
   tokens vs 0.7368 steady state; profile preload gives 0.7392.
   Persisted profile buys ~0.02 hit for ~500 tokens — nice, not
   load-bearing. s443's warm-start machinery can be v2.
6. **Policy regime split is real and large.** LFU wins skew
   (zipf1.0 f=0.31: 0.7368 vs LRU 0.6290); LRU wins temporal
   locality (0.6884 vs LFU 0.5173). TinyLFU admission (probe2) wins
   zipf1.0 outright (0.7409, near static 0.7432) and uniform
   (0.3118 ~ f) but collapses on temporal (0.5076): frequency
   admission actively blocks low-count temporal repeats. Faster LFU
   aging trades one regime for the other (age32: temporal +0.085,
   zipf1.0 -0.031; age16: temporal 0.6640, zipf1.0 0.6746). No
   tested single policy covers both regimes; segmented LRU
   (probation/protected) or regime-adaptive policy is the open
   design point, and G2's trace decides which regime is real.
7. **Quota vs global:** homogeneous layers — global gain <= 0.004
   (quota ~free, keep isolation). Hetero layers — LFU global gain
   +0.0137 at f=0.31, +0.0676 at f=0.55. Fixed quota wastes real
   slots only when layer skew differs a lot *and* f is large;
   floor+surplus pool is a PC-side refinement, not phone-critical.

Disk-ceiling translation (miss = (1-hit)*1.02 GB/token; DRAM caps
PC 14.8 / phone 7.1 tok/s from s443 assumptions): PC f=0.55 zipf1.0
LFU miss 0.142 GB/tok -> 17.6 tok/s @2.5 GB/s (DRAM-bound, disk not
binding) vs uniform 5.3 tok/s disk-bound. Phone f=0.31 zipf1.0 LFU
-> 3.7 tok/s @1.0 GB/s vs uniform 1.4; temporal LRU -> 3.1. So under
any skewed/local trace the shelf is viable on PC and usable on
phone; under uniform routing it is exactly s443's worst case and
only prefetch prediction (finding 2) can move it.

What this does not prove: anything about real Qwen4 routing. All
traces are synthetic; real top-k inclusion skew and temporal overlap
are gate G2, still needing the authorised GGUF. The harness accepts
a real trace by replacing `make_trace` output (sets[l,t] = routed
expert ids); policies, gates and translation carry over unchanged.

## Hypotheses checked

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | uniform online hit within 0.02 of f at 0.31/0.55; OPT >= f+0.10 at 0.31 | online 0.2924-0.3125 @0.31, 0.5325-0.5471 @0.55; OPT 0.6387 @0.31 (+0.33 over f) | held; OPT gap far larger than predicted — prediction ceiling is the story (finding 2) |
| H2 | zipf1.0 static ~0.79 @0.31, ~0.89 @0.55; LFU within 0.03 of static; LRU trails LFU >= 0.05 @0.31 | static 0.7432/0.8660; LFU 0.7368/0.8607 (within 0.007); LRU trails by 0.108 @0.31 | partially failed: static point values high by ~0.04 — top-k-without-replacement flattening (finding 3); policy ordering held strongly |
| H3 | temporal LRU >= 0.60 @0.31 and within 0.03 of LFU; admit2 within 0.02 of LFU | LRU 0.6884; LFU 0.5173 (LRU ahead by 0.171, not within 0.03); admit2 = LFU exactly | partially failed, direction reversed: recency does not merely match frequency under gap-1 locality, it crushes it. Belief update: s443 "LFU, pure LRU is wrong" is regime-dependent; policy must be chosen/adapted per measured trace regime |
| H4 | prefill admit-all drops hit >= 0.10 vs count-not-admit @0.31 zipf1.0; admit2 within 0.02 of LFU steady | admit-all 0.7392 vs count-not-admit 0.7391 (no drop); admit2 = LFU exactly | FAILED (first half): LFU counters + fast re-warm make prefill pollution a non-event at 500-token scale. s443 count-not-admit rule can be dropped for LFU; keep only if a recency policy ships and first-50-token transient matters |
| H5 | global-vs-quota gain < 0.02 homogeneous; >= 0.03 hetero @0.31 | homogeneous <= +0.0039; hetero LFU +0.0137 @0.31, +0.0676 @0.55 | partially failed: hetero gain at phone f is half the predicted line; quota cost concentrates at large f. Floor+surplus is PC refinement only |
| H6 | profile preload within 0.03 of steady; cold trails steady >= 0.10 (first 500 tok, zipf1.0 f=0.31) | preload 0.7392 vs steady 0.7368; cold 0.7176 (trails by 0.019) | partially failed: preload held, cold-start tax is ~5x smaller than predicted — LFU learns the ranking within ~500 tokens. Warm-start machinery demoted to v2 |
| H7 | PC zipf1.0 disk ceiling > 14.8 DRAM cap, uniform ~5.5; phone zipf1.0 >= 4 tok/s, uniform ~1.4; policy moves tok/s less than trace shape | PC zipf1.0 17.6 > 14.8, uniform 5.3; phone zipf1.0 3.7 (< 4), uniform 1.4; phone LRU-vs-LFU 2.6 vs 3.7 tok/s (+42%) vs trace 1.4 -> 3.7 | partially failed: phone zipf ceiling misses 4 tok/s line (H2 flattening propagates); trace shape still dominates policy, but policy is worth 42% on phone — not negligible |
| P1 | LRU prefill admit-all drops >= 0.10 vs count-not-admit | 0.6319 vs 0.6320 | FAILED: LRU re-warms in tens of tokens; pollution is transient-only (finding 4) |
| P2 | LFU age32: temporal +>= 0.05, zipf1.0 cost <= 0.02 @0.31 | temporal 0.5173 -> 0.6025 (+0.085); zipf1.0 0.7368 -> 0.7061 (-0.031) | partially failed: locality gain held, skew cost exceeds line — aging is a tradeoff dial, not a fix |
| P3 | TinyLFU within 0.03 of best-of(lru,lfu) on zipf1.0 and temporal @0.31 | zipf1.0 0.7409 (beats LFU); temporal 0.5076 (0.181 below LRU) | FAILED on temporal: frequency admission blocks low-count repeats. No tested policy covers both regimes (finding 6) |

Belief updates / next rows: (a) G2 routing trace is even more
decision-critical than s443 stated — it selects the policy regime
(skew->LFU/TinyLFU, locality->LRU/segmented), the quota design, and
whether prefetch prediction is optional or the only lever; (b) drop
or window the second-touch admission rule (no-op as stated); (c)
count-not-admit prefill and persisted-profile warm start demote to
v2; (d) next sim row if wanted: segmented-LRU / adaptive policy
across both regimes + first-50-token prefill transient + a
reuse-distance predictor prefetch sim against the OPT ceiling.
Nothing here authorises implementation or download; gates G1-G4
from s443 stand.

## Exploratory follow-ups (probe2) — hypotheses before running

Stated after sim.py results, before probe2.py ran; these do not replace
H1-H7 above. Motivated by three sim.py findings: admit2 was a no-op in
steady state (all experts pass 2 touches during warmup), prefill
admit-all did not hurt LFU, and LRU beat LFU by 0.17 on `temporal`.

- P1: under LRU (no frequency protection), prefill admit-all drops
  decode hit (tok 2000-2499, zipf1.0 f=0.31) by >= 0.10 vs
  count-not-admit. If P1 holds and H4 failed, count-not-admit is an
  LRU-family requirement, not an LFU one.
- P2: LFU aging period 32 tokens (vs 512) improves `temporal` f=0.31
  hit by >= 0.05 and costs <= 0.02 on `zipf1.0` f=0.31 — faster
  forgetting trades static-skew optimality for locality tracking.
- P3: TinyLFU-style admission (LRU eviction; admit a miss only if its
  aged count beats the LRU victim's count) lands within 0.03 of
  best-of(lru,lfu) on both `zipf1.0` and `temporal` at f=0.31 —
  one policy covering both regimes s443 worried about.
