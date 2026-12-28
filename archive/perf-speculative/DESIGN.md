# s169 design — speculative decoding without a second model

Status: design + acceptance bench only (README.md). No engine change.
All rates [VM t1] unless labelled; v17 bench-fair5: pp128 64.39,
decode 28.45 tok/s, pp/dec = 2.263, decode step 35.1 ms.

## 1. Acceptance math

Round: draft k tokens (cost d steps), verify all k in one batched
pass (cost c steps), accept longest correct prefix, +1 bonus/
correction token from the verify logits. Yield Y ∈ [1, k+1].
Speedup vs plain decode = E[Y] / (c + d), with fallback rounds
(no draft) costing 1 step for 1 token:

    speedup = tok/round / (coverage·(c+d) + (1−coverage)·1)

Iid per-token acceptance α, full coverage:
E[Y] = (1 − α^(k+1)) / (1 − α). Break-even α for c (d≈0):

| c (steps) | k=2 | k=4 | k=6 | k=8 | meaning |
|---:|---:|---:|---:|---:|---|
| 1.20 | .171 | .167 | .167 | .167 | fantasy batched verify |
| 1.50 | .366 | .336 | .334 | .333 | optimistic small-n kernel |
| 2.00 | .618 | .519 | .504 | .501 | compute-roofline small-n |
| 2.21 | .708 | .576 | .555 | .550 | ideal tlane rate, k=4: 5·28.45/64.39 |
| 3.98 | >1 | .886 | .803 | .774 | ideal tlane rate, k=8 |
| ~15 | >1 | >1 | >1 | >1 | existing chunk32 verify (measured) |

Why c can't go far below ~2 for k=4 here: verify does the same
~0.6 G element-ops per token as decode; best measured int-dot rate
is ~44 Gelem/s cache-resident (s133, AVX-VNNI-256 [VM t1]) and
prefill already achieves ~38 Gelem/s (64.39 tok/s). So 5 tokens
≳ 5·0.6/44 ≈ 68 ms ≈ 1.9 decode steps, before attention/logits
overhead. Weight streaming is not the floor (0.391 GB / 38.1 GB/s
triad ≈ 10 ms, s118) — compute is. **The pp/dec ratio 2.26 is the
whole story**: speculation pays iff E[Y] > (k+1)/2.26 at tlane rate,
i.e. mean accepted prefix ≳ 55% of the draft at k=4. ggml's ratio
3.22 (122.01/37.89) would need only ~40% — speculation gets easier
as prefill improves relative to decode, so revisit after prefill
wins, not before.

Measured prompt-lookup α (README): pooled gen 0.25 (n2k4) / 0.29
(n3k4); copy 0.59, JSON 0.50–0.69. Only copy/structured clears
α=0.576 at ideal-tlane c, and nothing clears it with the real chunk.

## 2. Draft options without a second model download

| draft | d | expected α | notes |
|---|---:|---|---|
| prompt-lookup n=2–3, k=4 | ~0 (hash map) | measured .25–.29 pooled, .5–.69 copy/JSON | zero training, exact-greedy bench done; adaptive gate (only draft on n=3 match or after a hit) trades coverage for α — n3k4 already ≈ break-even at ideal c |
| n-gram / suffix automaton over context+gen | ~0 | ≥ prompt-lookup | longest-match instead of fixed n; same bench harness can measure it |
| layer-skip self-draft (early exit, e.g. 14/28 layers + tied head) | ~0.5·k steps if run token-by-token — too much; batched draft cheaper | unknown, needs spike | draft cost eats the margin unless α high; measure α offline first by logging early-exit argmax vs final |
| Medusa-style heads | ~0 | n/a | needs training data/compute we don't have in-repo |
| Jacobi / lookahead decoding | ~1 verify-like pass/round | n/a | same c problem; no draft model needed but c≈2.2 at k=4 needs E[Y]>2.2 from fixed-point iteration — unmeasured, likely worse than lookup on copy text |
| real draft model (future, needs Jon's download OK) | ~0.1–0.3 | ~0.7 typical for same-family small draft | E[Y] k=4 ≈ 2.8 → ~1.27× at c=2.21, ~1.6× at c=1.5. This is the version that pays |

Recommendation: **don't build prompt-lookup speculation now.**
Sequence instead: (1) small-n batched verify kernel spike (below) —
it is also the multi-token decode kernel other work wants;
(2) re-run this acceptance harness for suffix-automaton draft
(cheap, offline); (3) if a draft model is ever authorised, this
design drops in unchanged with α re-measured.

## 3. Implementation plan in engine (when gated in)

Verify kernel (the real work):
- New `forward_verify(tokens[k+1], pos)` reusing decode weight
  layout (repacked), matvec generalized to matmat with n=k+1≤9
  activation columns sharing each weight block load/extract —
  NOT the tlane prefill chunk (32-lane padding, orig weights,
  c≈15). Target c ≤ 2.2 steps at k=4, stretch 1.5.
- Attention: each verify position attends [0, pos+i]; reuse
  `attn_decode_pair` per position (k+1× attention cost, small at
  ctx ≤ 512) or a small-n variant later.
- Logits: tied head matmat n=k+1 (Q6, 151936×1024 — the single
  biggest matvec; batching it is where much of c is won/lost).
- Bit-exactness: verify arithmetic order per token must match
  decode step exactly, else greedy stream diverges from plain
  decode. Gate: gen_sha identical with speculation on/off on
  pp128 gen128 (`6f9867799d6f`) + QA set. If batched kernels
  reorder reductions, that gate fails by design — decide then
  whether "same distribution, different rounding" is acceptable
  (it changes every downstream bench hash).

KV rollback: cache is pos-indexed fixed-cap arrays
(`kbase = (li*nkv+kv)*cap*d`, cap = prompt+gen, engine-v17
engine.rt:5733). Verify writes K/V at pos..pos+k; on accepting
a<k drafts, rollback is just `pos += a+1` — stale K/V beyond pos
is never read (attention spans [0,pos)) and is overwritten next
round. No copy, no extra allocation. Same for the bonus token:
its K/V is written by the next round's first verify/decode slot,
or explicitly if the round ends generation. EOS inside accepted
prefix stops generation; draft tokens after EOS are discarded
with the same pos truncation.

Draft lookup: hash map from n-gram (n=3) to last occurrence
position, updated as tokens commit; O(1) amortized. Cap draft
by remaining gen budget and cap−pos. Adaptive gate: skip drafting
for M rounds after a zero-accept round (measured coverage/α
tradeoff can tune M offline in this harness).

Sampler: greedy only for v1 (accept iff draft == argmax).
Temperature/top-k needs rejection sampling with draft distribution
— prompt-lookup has no distribution, so sampled mode either
disables speculation or accepts the distribution change explicitly.
Think/stop mask (`generatable`) must apply to verify argmaxes
exactly as decode.

Proof surface: engine is unproved (`--unproved -O3`); speculation
adds no proved-crate change. Keep it behind `--spec k` flag,
default off, until gen_sha gate + paired bench pass.

## 4. Gates before any engine work

1. Small-n verify spike: c(k=4) measured ≤ 2.2 steps [VM t1]
   paired vs decode step, bit-identical logits vs 5 decode steps.
2. Draft α re-measured with the exact gate (n, k, adaptive M) on
   this harness: pooled E[Y]/(coverage·c+1−coverage) > 1.05
   projected, or workload restricted to copy/structured.
3. Only then engine integration + gen_sha identity gate.

## 5. Update 2026-12-27 evening (s303): draft-model path re-priced

Inputs since §1–4: s200 row-lane verify FAIL (c_step ≈ 4.2);
s232 nibble-packed AVX512-VNNI verify c_matvec pooled 1.697,
c_step_est **2.169 vs gate ≤2.2** [VM t1 contended], per-run
medians straddle (2.090/2.192/2.224); s302 quiet rerun
cleared it reproducibly: c_step 2.174/2.177, margin ~1.1%
[VM t1], vnni512 N=1 c_matvec 0.606/0.614. s272 first quiet bench [VM t1]: combine candidate
paired pp 1.012 / dec 1.033 vs v17 (ranges straddle 1.0), so
the pp/dec ratio that caps speculation (§1) is essentially
unchanged; no prefill win has reopened prompt-lookup.

Re-priced at c = 2.169, k = 4, full coverage, speedup =
E[Y]/(c+d), E[Y] = (1−α^5)/(1−α):

| draft | α | E[Y] | d | speedup |
|---|---:|---:|---:|---:|
| prompt-lookup pooled (measured) | .25–.29 | ~1.20 yield | ~0 | **0.55× NO-GO** |
| prompt-lookup copy/JSON (measured) | .50–.69 | ~1.9–2.9 | ~0 | ~0.9–1.3× workload-gated only |
| break-even | ≈.57 | 2.169 | 0 | 1.00× |
| real draft model (typical, unmeasured here) | .70 | 2.77 | 0.1–0.3 | **1.12–1.22×** |
| real draft, strong | .80 | 3.36 | 0.2 | 1.42× |

Denominator warning (s232): vnni512 N=1 c_matvec pooled 0.607
[VM t1 contended] is itself a decode-kernel candidate. If it
lands, plain decode gets faster and c measured against the new
decode rises toward ~2.17/0.66 ≈ 3.3 step-equivalents —
speculation must be re-gated against whichever decode kernel
ships, not against v17. Sequence: quiet-verify done (s302) → decide
N=1 VNNI decode (upstream intrinsic / foreign-C trust, Jon) →
only then draft-model authorisation is worth asking for, with
α measured on this harness before any engine work. Gates §4
unchanged; gate 1 now reads c ≤ 2.2 **quiet, vs shipped decode**.

## 6. Re-gate 2026-12-27 (s339): foreign VNNI decode denominator

No new bench; arithmetic on s302 + s329. s329 quiet foreign
VNNI decode [VM t1]: paired c_matvec 0.694/0.690, c_step_est
~0.74 of a v17 decode step. If that body ships (Jon trust
decision, s305), verify cost in *new* decode steps is
c = 2.174 / 0.74 ≈ **2.94** (k=4), not 2.17. Break-even
α rises 0.57 → **≈0.73**:

| draft | α / yield | speedup at c=2.94, d=0 | with d=0.2 |
|---|---|---:|---:|
| prompt-lookup pooled (measured yield ~1.20) | .25-.29 | **0.41x NO-GO** | — |
| prompt-lookup copy/JSON (yield ~1.9-2.9) | .50-.69 | 0.65-0.99x | workload gate closes |
| real draft (typical, unmeasured) | .70, E[Y]=2.77 | 0.94x | 0.88x |
| real draft, strong | .80, E[Y]=3.36 | 1.14x | 1.07x |

Verdict: **speculation is NO-GO against a VNNI decode
denominator** unless a draft with measured α ≳ 0.73 (k=4,
d≈0) exists; the s303 "α=0.7 pays 1.12-1.22x" line only
holds vs v17 decode. Do not ask for draft-model download
authorisation on s303 numbers. Re-gate triggers, in order:
(1) Jon decides foreign-VNNI trust / upstream mixed verdict
(s305, upstream 03) — that fixes the denominator; (2) only
then measure draft α on this harness against that c;
(3) gate §4.1 restated: c(k=4) ≤ 2.2 **vs shipped decode**,
quiet [VM t1], bit-identical logits. Larger k barely helps
(break-even α → ~0.70 as k grows at c=2.94) and raises
verify attention/logits cost; k is not the escape hatch.
Prefill-side verify improvements (cheaper c itself, e.g.
verify reusing the foreign layout) would re-open this —
that is a kernel claim needing its own paired bench, not
an assumption.
