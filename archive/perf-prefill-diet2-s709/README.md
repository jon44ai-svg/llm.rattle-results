# perf-prefill-diet2-s709 — prefill quant/silu/qk diet round 2 (s709)

Overnight 2026-12-29 plan rank 4 (reprio #1 order
s697 > s699 > s709 > s708 > s710). Shipped
`engine-v20-residue` untouched; candidate derived by
anchor-asserted `transform.py` (rule 13: branch + patch +
bench dir, no new engine fork unless promotion gates pass).
s699 reprofile runs in parallel (board coordination only);
this lane prices from s673 pre-residue shares and does not
wait for it: quantize_repack 6.75% + qk 3.27% + silu 2.92%
= 12.94% of prefill [VM t1, s673, pre-residue v20; residue
deleted act-transpose/alloc 3.65% + bsum 0.46%, so these
shares are if anything larger post-residue].

NOT DEAD-ENDS #3 form: no fused SwiGLU+quantize (s147
0.65-0.79x, autovec destroyed), no amax-in-silu-loop, no
block staging. Every loop stays separate and in its shipped
shape; only redundant passes/copies and dependency chains
inside quantize / silu / qk are removed, each exact:

1. **quantize_block diet** (all callers; prefill is the
   priced share, decode gets the same exact code):
   - Finite guard (P0 #1) merged into the amax SIMD pass:
     `(x*0).simd_eq(0)` bitmask per chunk, same fail
     message/semantics (inf/NaN => x*0 is NaN != 0), deleting
     the separate 256-element scalar guard pass + reload.
   - amax / signed-max scan / qs passes widened f32x8 ->
     f32x16 (per-lane ops identical, max is exact and
     order-free for finite values; signed max still
     first-|x|==amax wins via trailing_zeros).
   - `quantize_block_to(x, qs_dst, bsums_dst) -> d` direct-
     write form; `quantize_token_major` writes qs/bsums/ad
     in place, deleting the tmp Q8K copy (256 B qs + 16 i16
     bsums per block) and zeroing tail lanes with SIMD
     stores. `quantize_block` wrapper keeps every other
     caller's ABI/semantics bit-identical.
2. **silu diet** (prefill loop only; decode silu untouched
   to keep the decode control clean): 4-wide unroll with
   independent exp chains (same f32 expression per element)
   + exact large-gate shortcut: `g >= 17.0` =>
   exp(-g) <= exp(-17) = 4.14e-8 < 2^-24, so `1.0+exp(-g)`
   rounds to exactly 1.0 and `(g/1.0)*up == g*up` bit-exact
   (30% margin under the 2^-24 rounding boundary, libm
   expf error << margin). No approximation, no formula
   change for |g| < 17.
3. **qk diet** (`qk_norm_rope_kv` d==128 path, prefill +
   decode share it): cos/sin f32x16 vectors for this pos
   loaded once and reused across all Q+K heads (same values,
   previously reloaded per head), q_norm/k_norm vectors
   loaded once per phase. ss scalar order per head is
   UNCHANGED (bit-identical inv); no reassociation.

## Hypotheses

Written and committed before any build/bench run in this
dir (CLAUDE rule 12). Priors: s673 shares above; plan
expected pp 1.02-1.06x bundled exact.

- H1 identity [VM t1]: BIT-identical — check.py ALL PASS,
  pp128/gen128 gen_sha `6f9867799d6f` all `--vnni` modes,
  f16 auto `4a9dee8c4031`, Paris all modes. Why: every
  transform above is per-element/per-lane identical or a
  proved-exact shortcut; ss order, epilogue order, TU ABI
  untouched. Any gen_sha move = bug, stop, do not bench.
- H2 KL [VM t1]: KL vs shipped residue = 0.0 (bitwise
  logits, s685 harness shape) if H1 holds; measured, not
  assumed, before any promotion claim. Non-zero KL with
  H1 held would mean score-path divergence = investigate.
- H3 prefill speed: paired pp128 candidate/shipped median
  **1.02-1.06x** on a clean stratum ([GH Actions t1]
  preferred, A/A in 0.98-1.02), pp512 same direction.
  Why: 12.94% combined share; quant diet removes ~1 of
  ~4 passes + tmp copy (est. 25-40% of quant share),
  qk removes per-head cos/sin/norm reloads (est. 15-30%
  of qk share), silu unroll+shortcut est. 5-20% of silu
  share => 2.5-4.5% of prefill before overlap/noise.
  Row gate: paired pp >= 1.02 exact => keep as stack
  candidate; < 1.02 => park (kill line, plan §2 rank 4).
- H4 decode control: paired decode 0.99-1.01x clean
  stratum (quantize/qk code is shared with decode, so a
  small decode gain is possible; a decode regression
  >1% sustained = investigate before keeping).
- H5 promotion: ONLY per plan §5 — identity + KL 0.0 +
  paired pp >= 1.05 with decode >= 0.99 (or dec >= 1.05 /
  pp >= 0.99), A/A in gate, on [GH Actions t1] and/or
  RunPod slot, CI green, notebook synced, rollback
  recorded. Expected pp 1.02-1.06 straddles 1.05, so
  promotion is possible but not predicted; 1.02-1.05 =
  exact stack candidate parked for s697/s702 stacking,
  NO pointer flip from this lane. Contended [VM t1]
  numbers alone never promote.
- Load gate: [VM t1] absolutes unquotable under parallel
  overnight waves; VM paired ratios direction-only, clean
  magnitude from GH Actions paired interleaved rounds
  with A/A arm (bench harness manifest, rule 14).

## Method

`transform.py` derives candidate `engine.rt` from
`../engine-v20-residue/engine.rt` (anchor-asserted, fails
loud on drift) into a build dir with copies of the TU
sources/build.py; shipped dir never modified. Identity:
candidate `check.py` shape (all vnni modes + f16 + Paris).
KL: s685 score-dump transform on shipped vs candidate.
Bench: bench/harness manifest (paired interleaved, A/A,
gen_sha asserted every run) [VM t1] direction + GH Actions
workflow `bench-s709.yml` clean stratum pp128/pp512 +
decode control. Also lands DEAD-ENDS #31 (s698 g4 kill,
incl. EPYC 9V74 numbers from closed PR #383) in this PR.

## Interim results + ablation amendment (before rerun)

Identity H1 HELD: check.py ALL PASS [VM t1 contended],
gen_sha `6f9867799d6f` all --vnni modes, f16
`4a9dee8c4031`, Paris; Actions identity PASS both arms
runs 52411179848 [EPYC 9V74] + 52413265770 [EPYC 7763].
KL H2 HELD: KL(candidate||shipped) mean/max 0.000e+00,
max|logprob diff| 0, top1 32/32 [VM t1] (kl.log).

Paired bench run 52413265770 [GH Actions t1, EPYC 7763
(AVX2, no AVX-512), 9 rounds, A/A in gate, identity_ok]:
pp128-pp candidate paired **1.0183x** (median 55.8 vs
shipped 54.78 tok/s, A/A 1.0009) — below the 1.02 row
gate; pp128-tg candidate paired **0.9850x** (26.24 vs
26.58, A/A 0.9992) — decode regression, H4 band broken.
pp512 shapes ran but notices truncated them (workflow
notice filter fixed in ablation PR). Run 52411179848
[EPYC 9V74] also completed identity PASS with non-pass
verdict, numbers lost to artifact/log redirect refusal
(disclosed, not quoted). H3 predicted 1.02-1.06: FAILED
low on 7763 stratum (1.0183); H5 promotion: NO (needs
pp>=1.05). As-is bundle = park per kill line.

- H6 ablation (pre-registered before rerun): dropping
  the qk cos/sin+norm preload (24 live f32x16 vectors =
  48 ymm on AVX2-only 7763, spill suspect; qk is shared
  prefill+decode) while keeping quant+silu diet will
  move pp128-pp paired to >=1.02 and pp128-tg to
  >=0.99 [GH Actions t1, same manifest/rounds, A/A in
  gate]. Why: quant+silu shares (6.75+2.92%) carry the
  pp gain; qk preload reloads were L1-hot, so its
  removal costs little pp and removes decode spill.
  If H6 fails either line: park whole bundle, row done
  with kill evidence, no further ablation tonight.
  Identity/KL must re-pass (exact subset of exact bundle;
  gen_sha asserted in workflow every run).

## Hypotheses checked

- H1 identity: **HELD.** check.py ALL PASS [VM t1
  contended] gen_sha `6f9867799d6f` all --vnni modes,
  f16 `4a9dee8c4031`, Paris; Actions identity PASS both
  arms runs 52411179848 [9V74], 52413265770 [7763],
  52416949907 [9V74 skip-qk]. Exact as constructed.
- H2 KL: **HELD.** KL(candidate||shipped) mean/max
  0.000e+00, max|logprob diff| 0, top1 32/32, top4
  share 0 [VM t1, kl.log]. Bitwise logits.
- H3 prefill 1.02-1.06: **FAILED low.** Full bundle
  pp128-pp paired **1.0183x** [GH Actions t1 EPYC 7763,
  run 52413265770, 9 rounds, A/A 1.0009, identity_ok];
  skip-qk pp128-pp **1.0025x** [EPYC 9V74, run
  52416949907, A/A 1.0016]. Both below 1.02 row gate.
  Skip-qk pp512-pp 1.0229x [9V74, A/A 0.9939] passes
  its shape gate but the row gate is pp128; strata
  differ between runs, no cross-stratum ratio claimed.
  The 12.94% s673 share over-priced deletable work:
  guard/widen/copy removal is worth ~0.3-1.8% pp
  depending on stratum, not 2.5-4.5%.
- H4 decode 0.99-1.01: **FAILED full bundle, held
  skip-qk.** Full bundle pp128-tg 0.9850x [7763,
  A/A 0.9992]; skip-qk pp128-tg 1.0039x / pp512-tg
  0.9945x [9V74, A/A 0.9991/0.9907]. Consistent with
  qk preload spill on AVX2, not proven (strata differ).
- H5 promotion: **NO.** pp < 1.05 on every stratum;
  plan §5 gates not met despite identity+KL exact.
  Shipped engine-v20-residue untouched, no pointer flip.
- H6 ablation: **FAILED pp128 line** (1.0025 < 1.02),
  decode line held. Per pre-registration: park whole
  bundle, no further ablation tonight.

Verdict s709: **PARK.** Exact quant/silu(/qk) diet is a
real but sub-gate pp win (1.00-1.02x stratum-dependent,
pp512 1.0229x skip-qk [9V74]); stack candidate only if
a future promotion stack (s697 B-tile / s702) wants a
free exact ~1-2% pp with decode held — re-gate paired
on the stack stratum before stacking, do not assume
additivity. Dir archived on close (rule 13; workflow
paths updated). DEAD-ENDS #31 landed in PR #388.
