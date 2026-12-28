# s537 Sampler repetition penalty probe [VM]

Scope (disjoint: this dir only; no engine/sampler/kanban edits, no
downloads, no promotion): does llm.rattle have a repetition penalty,
what exactly would llama.cpp-compatible semantics be, where must it sit
in the pipeline, and what does it cost to add? Reference for semantics:
local `~/workspace/llama.cpp` (`src/llama-sampler.cpp` penalties sampler,
`common/sampling.cpp` chain order, `common/common.h` defaults,
`common/arg.cpp` validation). Shipped engine: `engine-v19-kvauto`.
Oracle: `sampler/reference.py` (s161/s162). This is a probe/spec, not
an implementation in the engine.

## Hypotheses

Written before running `check.py` (CLAUDE rule 12):

- H1 (absent today [VM static]): neither the sampler oracle
  (`sampler/reference.py`: mask/temp/top_k/top_p only) nor the shipped
  engine (CLI `--temp/--top-k/--seed`, `sample_token(logits, mask,
  temp, top_k, rng, ...)`) has any repetition/frequency/presence
  penalty or token-history input. A disabled-by-default penalty
  (llama defaults: `penalty_repeat=1.0`, `penalty_last_n=64`) would
  therefore be bit-identical to today on every existing gate
  (gen_sha unchanged) — why: 1.0/last_n=0 short-circuits before any
  logit is touched.
- H2 (exact llama semantics [VM]): for each distinct token id in the
  last `penalty_last_n` accepted tokens (prompt tokens included —
  `common_sampler_accept` is fed prompt ids), if `logit > 0`:
  `logit /= penalty_repeat`, else `logit *= penalty_repeat`
  (so 0.0 is unchanged and negative logits get *more* negative; the
  naive always-divide would wrongly boost negative logits).
  Repeat penalty is count-independent (presence in window only;
  frequency penalty `count*alpha_f` and presence `alpha_p` are
  separate additive terms applied after the multiplicative step).
  A token leaving the ring window is fully unpenalized again.
  `penalty_repeat < 1` is legal and *boosts* repeats; `<= 0`,
  non-finite, or reciprocal-overflow values are rejected.
- H3 (pipeline order [VM]): llama's default chain puts penalties
  FIRST, before top_k/top_p/temperature. Order vs top_k and greedy
  matters (penalizing before truncation can admit a token that
  truncation-first would have excluded; penalizing can flip greedy
  argmax), while order vs temperature is mathematically a no-op
  (both are per-token scalings; only f32 rounding can differ).
  Therefore our spec must be: mask/penalty on raw logits -> temp ->
  top_k -> top_p, and greedy must see penalized logits too.
- H4 (effect size / loop breaking [VM synthetic]): greedy loop with
  repeated-token logit 2.0 vs best alternative 1.9 flips iff
  `penalty > 2.0/1.9 = 1.0526...`, so llama-server-style 1.05 does
  NOT break this loop but 1.1 does; symmetrically repeated -1.0 vs
  alternative -1.05 flips at penalty 1.1 (to -1.1) but not 1.05
  (-1.05, tie -> lowest id wins, may or may not flip). No exemption
  for EOS/specials: an `<|im_end|>` inside the window (normal in a
  chat prompt's previous turn) gets penalized like any token,
  delaying stop — matching llama, a behaviour to pin, not fix
  silently.
- H5 (cost + integration fence [VM]): applying the penalty is
  O(distinct ids in window) <= `penalty_last_n` (64 default) scatter
  updates, ~2374x fewer touches than a vocab-wide (151936) scan, so
  on the temp>0 path (logits already materialized) it is negligible
  vs decode. BUT the shipped greedy path usually never materializes
  logits: fused `argmax_r32_q6` / `argmax_masked_simd` take only an
  additive `mask_bias`, and a sign-dependent multiplicative penalty
  cannot be expressed as a precomputed additive bias (bias =
  penalized - raw depends on the unknown raw logit). Enabling
  penalty>1 in greedy therefore forces the materialized-logits path
  (0.58 MiB f32 write+scan) or a penalty-aware fused kernel — that
  decode cost, not the 64 updates, is the real price, and it must be
  benched before any default-on decision. Disabled (1.0) must keep
  the fused path.
- H6 (f32 exactness [VM]): engine and llama compute in f32; a Python
  f64 oracle will disagree with f32 on near-tie penalized logits.
  The spec/probe must round each penalized logit to f32 (and use the
  f32 penalty), or golden vectors will flake against the engine.

## Findings [VM]

Run: `python3 sampler-repetition-s537/check.py` (`results.txt`),
exit 0, ALL PASS 33/33.

- Absent today: no penalty/history anywhere in `sampler/reference.py`
  or shipped `engine-v19-kvauto` (CLI `--temp/--top-k/--seed` only;
  `sample_token` takes no history). Disabled defaults
  (`penalty_repeat=1.0` or `penalty_last_n=0`, llama's defaults with
  last_n=64) are bit-identical — a default-off implementation cannot
  move gen_sha or any existing gate.
- Exact semantics pinned (f32): window = last `last_n` accepted ids
  **including prompt ids**; per distinct id in window,
  `logit>0 ? logit/=p : logit*=p` (0 unchanged, ±inf preserved, so
  masked tokens stay masked); count-independent (freq
  `count*alpha_f` + presence `alpha_p` are separate additive terms
  after); leaving the window fully unpenalizes; `p<1` boosts;
  `p<=0`/non-finite/reciprocal-overflow and `last_n<0` rejected.
  Golden: `p=1.1, hist=[0,1,2], logits=[2,-2,0,1.9] ->
  [1.8181818, -2.2, 0, 1.9]`.
- Order: penalties first (llama default chain), i.e. our pipeline
  becomes mask+penalty on raw logits -> temp -> top_k -> top_p, and
  greedy argmax over penalized logits. Penalty-before-top_k admits
  tokens truncation-first would drop (probe: top1 flips id0->id1);
  temp order is argmax-invariant (exact f32-equal in probe case).
- Effect: loop 2.0 vs 1.9 needs `p > 1.05263` to break — 1.05 does
  not, 1.1 does; negative-logit loop flips symmetrically at 1.1;
  exact ties go to lowest id. EOS is NOT exempt: `<|im_end|>` from a
  previous chat turn inside the 64-token window is penalized and can
  delay stopping (llama-identical; pin it, don't silently exempt).
- Cost/fence: scatter over <=64 distinct ids (2374x fewer touches
  than a 151936 scan) is negligible on the temp>0 path where logits
  are already materialized. The real price is greedy: fused
  `argmax_r32_q6`/`argmax_masked_simd` accept only additive
  `mask_bias`, and the required bias depends on the raw logit
  (bias(2.0)=-0.1818 vs bias(4.0)=-0.3636 at p=1.1), so penalty-on
  greedy must materialize logits (0.5796 MiB f32) + scan, or grow a
  penalty-aware fused kernel. That decode delta needs a bench
  ([VM t1] paired, penalty on/off) before any default-on call;
  penalty-off must keep the fused path exactly.
- f32 is normative: f64 oracle values differ observably
  (0.90909096 f64 vs 0.90909088 f32 in probe) — golden vectors and
  any oracle extension must round penalized logits to f32.

Net verdict: spec is fully pinned and cheap to add default-off;
the only open decision is greedy-path cost when enabled. Suggested
implementation row (not done here, disjoint probe): `--repeat-penalty
F --repeat-last-n N` (defaults 1.0/64, validation above), history =
prompt+generated ring, penalty applied to materialized logits before
`sample_token`/argmax, fused greedy bypassed iff p!=1.0 && last_n>0,
golden above + gen_sha-unchanged-at-default gate, then paired
[VM t1] decode bench penalty-on vs off. No engine/sampler/kanban
edit, no promotion.

## Hypotheses checked

| # | predicted | measured [VM] | verdict |
|---|---|---|---|
| H1 | no penalty in oracle/engine; disabled = bit-identical | static grep clean; 1.0 and last_n=0 identity exact | held |
| H2 | sign rule, count-independence, window exit, p<1 boost, validation | all exact in f32; naive-divide negative-boost shown | held |
| H3 | order vs top_k/greedy matters, vs temp no-op | top1 survivor flips; temp orders f32-equal, argmax same | held |
| H4 | 1.05 no flip / 1.1 flip at threshold 1.05263; EOS not exempt | 1.9048>1.9 no flip; 1.8182<1.9 flip; im_end penalized, argmax moves | held |
| H5 | <=64 scatter negligible; greedy fused path is the fence | 2374x fewer touches; additive bias impossible (logit-dependent); 0.5796 MiB materialization | held |
| H6 | f64 oracle disagrees with f32 | 0.90909096 vs 0.90909088 | held |
