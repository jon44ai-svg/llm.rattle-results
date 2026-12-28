# perf-embedcache-s477 — decode embedding row cache probe (s477, 2026-12-28)

Foreign-C micro spike + token-stream analysis only; shipped
`engine-v19-kvauto` and candidate `engine-v19-kvauto-decode2`
untouched, nothing integrated, no promotion (Jon's call).
Disjoint dir on `quill/s477`. No downloads, no VNNI, no
Qwen 3.5/3.8/4.

## Audit: what decode pays today

Per decode step, `embed_any` (decode2 `engine.rt:6056`, same in
shipped) dequantizes exactly one tied-embedding row: Qwen3-0.6B
h=1024, vocab=151936, token_embd Q6_K repacked r32
(`rep_kind==2`). For token `tok`: 4 blocks x `extract_q6_wc`
(256 i8 loads at stride 32 B from `rep.c`, i.e. 1024 strided
byte loads touching ~512 cache lines / 32 KiB of the 155.6 MiB
`rep.c`) + 1024 scalar `x = d * scale * wc` f32 ops, with
strided `rep.d`/`rep.scales` loads. The row was last touched
during the previous step's argmax head stream over the whole
167.7 MB tied head, so its lines are cold (L3 here 16 MiB)
unless the same token repeats soon. Prefill pays the same per
prompt token (128x in pp128) but amortized over matmat.

Candidate: cache dequantized f32 rows (4 KiB each) keyed by
token id — 1-entry last-token, or small direct-mapped/LRU
(16/64/256 entries = 64 KiB/256 KiB/1 MiB). Hit = tag check +
4 KiB memcpy into `x`; miss = current path + 4 KiB fill copy.
Exact by construction (cached bytes are the exact f32 row;
copy is bit-identical), provided the cache is invalidated
never (weights immutable after load) and keyed on full token
id. Full-table f32 dequant (622 MiB) is out of scope (RSS).

This probe prices, in a C micro replicating the rep layout
(stride-32 extract + scalar dequant, rows reduced to 65536 so
`rep.c` is 64 MiB — still 4x L3, random-token misses stay
DRAM-cold; layout/stride exact, labelled model):
cur (cold random tokens), curAA (A/A control), curhot (same
token repeated, best case for cur), hit (tag+memcpy, rotating
slots), missfill (cur + fill copy). Timing
`CLOCK_THREAD_CPUTIME_ID`, `taskset -c 3` [VM t1] (s471
lesson: wall clock unusable at wave loadavg ~6).
Plus hit-rate analysis (`hits.py`) on real token streams in
repo: bench-decode2 pp128 prompt+gen128, Paris verify gen,
bench-fair6 gen128 — LRU and direct-mapped hit rates for
cache sizes 1/8/16/64/256/1024, decode-input sequence and
prompt sequence separately. C -O3 may vectorize the dequant
inner loop where rattle may not, so cur price is a lower
bound on engine cost; the gate arithmetic uses it as such
(if the bound already fails the gate by a wide margin, the
verdict needs the engine-side scalar factor stated).

## Hypotheses (written before runs, rule 12)

- H1 (exactness): cached-row memcpy is bit-identical to cur
  dequant for every token tested (memcmp, incl. after eviction
  and refill, and tag-mismatch never returns a wrong row)
  [VM t1]. Why: cache stores the exact f32 bytes cur produced.
- H2 (cur price): cold cur costs 1-10 us/step [VM t1,
  CPU-time]. Why: ~512 cold lines at DRAM latency with
  memory-level parallelism (~8-16 outstanding, ~80 ns) =
  2.5-5 us, plus 1024 scalar f32 ops ~0.3-1 us; sibling cache
  pollution may inflate. curhot (same token) <= 1 us.
- H3 (hit price): hit (tag + 4 KiB memcpy, rotating slots)
  costs 0.05-0.5 us, i.e. >=5x cheaper than cold cur; missfill
  adds <=0.5 us over cur. Why: 4 KiB from L2/L3 at
  >=20 GB/s is ~0.2 us; fill is one extra 4 KiB store stream.
- H4 (hit rate): on bench-decode2 gen128 decode inputs
  (80 unique / 128), LRU-64 hit rate 25-50%, LRU-16 15-40%,
  1-entry (consecutive repeat) <5%. Prompt128 hit rates
  higher (function tokens/specials repeat). Why: greedy text
  repeats function words/punctuation within short windows.
- H5 (decode translation / gate): expected saving
  = hit_rate*(cur-hit) - (1-hit_rate)*fill_overhead
  <= ~3 us/step even at LRU-256, = <=0.01% of the 32.7 ms
  decode step (bench-fair6 30.55 tok/s [VM t1]); the 1.01
  integration gate needs ~327 us/step, >100x more than the
  entire embed cost. Predicted verdict: priced null,
  bundle-only at most (take a 1-entry or small cache free if
  embed_any is touched for another reason); no own
  promotion/bench cycle. Falsifier: cold cur >= 50 us/step
  (e.g. rattle scalar extract far slower than C model), which
  would reopen an engine-side A/B.

Gate: integration claim only if H1 exact AND modelled decode
gain >=1.01. H5 predicts the gate fails on arithmetic; then
the row closes as priced-null with the cache design recorded
as bundle-only. Exactness failure kills the candidate
regardless of speed.

## Hypotheses checked (2026-12-28, `run.txt` + confirm `run2.txt`)

Method: C micro above, 15 rounds x 5000 iters, order rotated,
`CLOCK_THREAD_CPUTIME_ID`, `taskset -c 3` [VM t1], loadavg
7.7->8.1 (run1) / ->9.3 (run2). Hit rates from `hits.py`;
note bench-fair6 pp128 stream is token-identical to
bench-decode2 (same ids/gen), so it is not an independent
stream; Paris verify gen is only 10 tokens (EOS), decode
inputs 9 — small-n, reported but not weighted.

Medians run1/run2 [VM t1]: cur 4.047/4.481 us, curAA
4.075/4.599 (paired A/A 1.007/1.021), curhot 1.847/1.795,
hit 0.056/0.059, missfill 4.148/4.830 (paired missfill/cur
1.041/1.075). Hit rates (pp128gen128): decode cold LRU
16/64/256 = 0.150/0.362/0.378, DM 0.110/0.244/0.276;
decode warm-from-prompt LRU = 0.157/0.449/0.465,
DM = 0.150/0.323/0.362; 1-entry = 0.000 (zero consecutive
repeats in 127 decode inputs); prompt cold LRU-64 = 0.750
(32 unique / 128), DM-64 = 0.406 (slot collisions on
specials/function ids — DM wastes the small cache).

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 | bit-identical incl. evict/refill/collision | 44/44 memcmp PASS both runs | held |
| H2 | cold cur 1-10 us; curhot <=1 us | cur 4.05/4.48 us; curhot 1.85/1.80 us | held cold; hot sub-prediction failed — scalar extract+dequant compute alone is ~1.8 us, cold lines add ~2.3 us |
| H3 | hit 0.05-0.5 us, >=5x cur; fill <=+0.5 us | hit 0.056/0.059 us (paired hit/cur 0.014/0.013, ~72x); missfill +0.10/+0.35 us median | held |
| H4 | LRU-64 decode 25-50%, LRU-16 15-40%, 1-entry <5% | LRU-64 cold 36.2% / warm 44.9%; LRU-16 15.0%/15.7% (low edge); 1-entry 0% | held |
| H5 | saving <=~3 us/step, <=0.01% decode, gate fails >100x | LRU-64 warm: 0.449*3.991 - 0.551*0.101 = 1.74 us/step = 0.0053% of 32.7 ms; DM-64 warm 1.22 us; LRU-256 warm 1.80 us; even 100% hit = 3.99 us = 0.012% | held |

Prefill side, same arithmetic: prompt LRU-64 saving
2.97 us/token x 128 = 0.38 ms vs ~1.95 s pp128 = 0.02% —
also null. Engine-side caveat: C -O3 cur is a lower bound on
rattle scalar cost, but the falsifier was cur >= 50 us; to
reach the 327 us gate at 44.9% hit rate the engine embed
would need ~730 us/step, ~180x the C model — not credible
for 1024 strided loads + 1024 f32 ops (curhot shows the
compute floor is ~1.8 us in C; even a 10x engine factor
gives ~0.05% decode).

## Verdict

**Priced null, bundle-only.** A dequantized-row cache is
exact (H1) and hits are ~72x cheaper than cold dequant, with
a real 36-45% LRU-64 hit rate on greedy decode — but the
whole embed step is only ~4 us of a 32.7 ms decode step, so
the expected saving is ~1.7 us/step = 0.005% decode [VM t1,
modelled], ~188x below the 1.01 integration gate. Do not
spend a promotion/bench cycle on it. If `embed_any` is
touched for another reason, the free form is LRU-64 f32 rows
(256 KiB, shared prefill->decode so prompt warms it; DM-64
loses ~1/3 of hits to collisions, 1-entry is worthless at
0% consecutive repeats) — expected +0.005% decode, +0.02%
prefill, exact. No engine change, no promotion claim.
