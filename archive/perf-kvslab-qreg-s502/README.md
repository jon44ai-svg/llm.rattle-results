# perf-kvslab-qreg-s502 — KV slab reuse v2, q-register form (s502)

## Why v2 is a different form, not a re-run of s419/s464

- s419 slabBQ shared each K/V row across BQ query tokens **and both GQA
  heads**: slab2 = 2 tok x 2 heads = 32 q-chunk vars + 16 dot accs
  (phase 1) / 32 out accs (phase 3) against 32 zmm registers. Result:
  bit-identical, 0.70-0.81x paired [VM t1]; spill/reload ate the saved
  loads. s464 put slab2 in-engine: attn 0.71x, dead. DEAD-ENDS #14
  parks that exact-arithmetic form; pointer tweaks do not reopen it.
- s464 kvouter (loop swap only, shipped head-pair share, slab
  L2-resident across chunk): attn paired 1.005/1.093, mins parity —
  neutral within noise.
- Untested cell: share each K/V row across **2 query tokens x 1 GQA
  head** (parity loop over the 2 heads of a kv head). q-register
  budget is then identical to shipped pair-share: q0-q7 + r0-r7 =
  16 zmm held across the s loop, 8 dot accs, 16 out accs. Load and
  instruction counts per (kv, s) are also identical to shipped (one
  K/V row load feeds 2 dots / 2 out-acc sets either way); what
  changes is only (a) which two q rows share the load (same head,
  adjacent tokens vs same token, paired heads) and (b) loop order /
  slab residency. If slab reuse has any exact-arithmetic win left,
  it must show here, where spill cannot be blamed.

## Design

Micro harness only (gen.py -> attn_qreg.rt); no shipped dirs touched,
no engine copy, no promotion. Arms, all same signature as shipped
`attn_prefill_pair` (engine-v19-kvauto, li=0):

- **A_ship**: exact extracted shipped body (t outer, kv middle,
  2-head pair-share).
- **A2_ctrl**: A_ship again (A/A noise control).
- **B_qreg2_kvouter**: kv outer, parity p in {0,1}, token pairs
  (t, t+1), head h=2kv+p for both tokens. One kv head's K+V slab is
  streamed for all token pairs consecutively (slab-resident), then
  the other parity re-streams it. q regs: token t q0-q7, token t+1
  r0-r7. Shared main s loop s <= pos_t; causal tail s = pos_t+1 for
  token t+1 only, same arithmetic. scores/probs = token t,
  scores_b/probs_b = token t+1 (same buffers as shipped).
- **C_qreg2_touter**: identical body, loop order token-pair outer,
  kv middle, parity inner (cycles all 8 slabs between token pairs,
  like shipped cycles them between tokens). B vs C isolates slab
  residency from token-share.

Numerics: per-head op order is operation-for-operation shipped
(4-acc dot chunk pattern, reduce_sum tree, *scale, scalar
exp/denom/divide ascending s, 8-acc weighted-V ascending s; tail
element appended in ascending order). Outputs must be bit-identical
to A. n must be even in this micro (64/128); an engine form would
need an odd-n tail (single-token fallback) — noted, not built here.

Units [VM t1], taskset -c 3, paired interleaved rounds, order
rotated, round 0 warmup discarded, load recorded:
- ctx~480: n=64, chunk_start 448, cap 512, NL=8 layer buffers
  rotated (s464 micro unit; per-kv K+V slab 512 KiB, fits L2).
- ctx~1984: n=128, chunk_start 1920, cap 2048, NL=4 (per-kv slab
  2 MiB > 1 MiB L2; layer KV 16 MiB ~ L3).
Inputs splitmix U[-1.5,1.5] q/k, U[-0.5,0.5] v, as s419/s464.

Gate (this row): bit-identical AND B paired attn >= 1.05x vs A at
ctx~480 [VM t1] (attn ~18% of pp512 per s464, so 1.05 attn ~
0.9% pp — below that, engine churn is not worth it) with min-ms
ratio >= 1.03, before any engine-candidate follow-up row. The old
s419 1.3x attn gate is explicitly not expected here; v2 asks
whether the register-budgeted form beats shipped at all. Below
gate = park slab reuse in exact form for good (DEAD-ENDS #14
stands, reopen only via documented-order broadcast-GEMM).

## Hypotheses

Committed before any bench/probe run of this harness
(2026-12-28 ~04:27 IST, loadavg 7.98/5.03/4.22 on 4 cores —
wave-contended; paired ratios + A/A + mins are the evidence).

- H1 (correctness): B and C bit-identical to A (bad_bits=0 over
  NL x n*16*128 outputs) at both ctx [VM t1]. Why: per-head op
  order unchanged; causal tail exact, no masking. Any bad bit
  fails that arm regardless of speed.
- H2 (B speed ctx~480): paired median B/A 0.97-1.08x [VM t1].
  Why: identical load/instruction counts to A and identical
  register budget, so no spill term (s419's killer) and no load
  saving either; only slab L2 residency + q-row locality differ.
  s464 kvouter residency alone was 1.005/1.093 noisy, mins parity,
  so a large gain would contradict s464. Gate 1.05 sits inside
  the range, not guaranteed.
- H3 (C speed + isolation ctx~480): paired median C/A 0.95-1.03x
  and B >= C, B-C within 0.05 [VM t1]. Why: C has token-share
  without residency; if token-share itself (vs head-share) cost
  anything, C < A shows it; B-C is the pure residency term.
- H4 (B speed ctx~1984): paired median B/A 0.98-1.12x, and B's
  gain at ctx1984 >= its gain at ctx480 [VM t1]. Why: per-kv slab
  2 MiB > L2 and layer KV ~L3, so shipped slab cycling spills
  further; with spill removed by construction, residency should
  matter more here than at ctx480 — the opposite pattern to s419,
  where spill grew with ctx. If B still <= 1.00 at ctx1984,
  residency is worth nothing in exact form at any ctx tested.
- H5 (noise): A2/A paired median within 0.95-1.05 at both ctx
  [VM t1]. If H5 fails, medians are inconclusive: fall back to
  min-ms ratios and one rerun before any claim. Paired spread
  (max-min) > 0.15 expected under current load; spread alone does
  not fail H5, median does.
- H6 (C ctx~1984): paired median C/A 0.95-1.05x [VM t1], <= B.
  Why: same reasoning as H3 at larger ctx; C cycles 16 MiB layer
  KV between token pairs like shipped does between tokens.

## Interim run1 (run1.txt, load 3.58/4.29/4.00 -> 6.60/4.88/4.34)

Bit-identical everywhere (bad_bits=0/1048576, both ctx, all arms).
But absolutes are ~5-8x the s464 quiet unit (A ctx480 med
167.1 ms vs s464 21.7 ms; A ctx1984 med 1025 ms): heavy steal /
co-runner contention, not a quiet [VM t1] measurement. Paired
medians: ctx480 B 1.425 (min-ratio 0.931), C 0.996, A2 0.976;
ctx1984 B 1.542 (min-ratio 1.703), C 1.012, A2 1.074. B >> A
under contention while C ~ A is either (a) slab residency paying
only when L3/DRAM are contended (L2-private serving), or (b) an
order/aliasing artifact of coarse per-arm rounds (each arm-round
~1.3 s ctx480, rotation may alias with co-runner waves; B follows
A in 3/4 of rounds). s464 kvouter residency was neutral quiet, so
run1 alone cannot claim the 1.05 gate. Run2 discriminates:
fine-grain interleaving (arms rotated per layer, paired per
round x layer) plus arm D = s464 kvouter head-share body exact,
the other slab-resident form, in the same harness.

## Hypotheses (v2, committed before run2; informed by run1)

- H7 (replicability, fine grain): B paired median ctx480 >= 1.15x
  [VM t1] if loadavg1m stays > 4 during run2. Why: if run1's B
  gain is residency-under-contention, per-layer rotation keeps it;
  if it was round-order aliasing, fine grain collapses B to ~1.0.
  Collapse = run1 artifact, B parked on s464-quiet logic.
- H8 (mechanism, D control): D_kvouter paired median within 0.10
  of B at ctx480 [VM t1]. Why: D and B are both slab-resident
  with identical load counts; residency mechanism predicts
  D ~ B >> A under contention (and D ~ A quiet per s464). If
  D ~ 1.0 while B >> 1, mechanism is token-share/parity or
  codegen, not residency — then inspect generated code before
  any claim, load-count argument says that should not happen.
- H9 (controls): C and A2 paired medians within 0.95-1.05 at
  ctx480 [VM t1] under fine grain. If A2 fails, run2 medians are
  inconclusive regardless of B.
- H10 (ctx scaling): B paired median ctx1984 >= B ctx480 [VM t1]
  under contention. Why: larger slab / layer KV vs L3 makes
  non-resident re-streaming (A/C) pay more contention tax.
- Gate unchanged and explicitly quiet: contended gains, however
  large, do not meet the 1.05 engine-candidate gate. If load
  never drops, verdict is "exact + contended-robust, quiet owed",
  not a promotion candidate.

## Results run2 (run2.txt, load 7.72/5.38/4.53 -> 9.07/6.84/5.22)

Fine-grain per-layer rotation, paired per (round, layer):
ctx480 (48 paired): B 0.864 (med 76.0 vs A 62.3 ms, min-ratio
0.804), C 1.095 (med 60.0, min-ratio 1.013), A2 1.023,
D 1.165 paired but med 60.0 / min-ratio 1.005 (parity).
ctx1984 (16 paired): B 1.025 (med 1118 vs A 1106, min-ratio
1.022), C 1.075, A2 1.026, D 1.270 (med 900, min-ratio 1.207).
Bit-identical all arms both ctx again (bad_bits=0/1048576).
Absolutes still 2-6x quiet (A ctx480 min 46.3 vs s464 20.5 ms):
no quiet measurement was obtained tonight.

Confound that caps every paired number here: cyclic rotation
fixes each arm's predecessor (B after A, C after B, A2 after C,
D after A2, A after D), so predecessor cache-warming is arm-
correlated — D's paired 1.165 at ctx480 with med/min parity is
that artifact visible. Medians/mins across arms are the more
robust read under this load, and they say: B slower at ctx480,
parity at ctx1984; C/D/A2 ~parity at ctx480.

## Hypotheses checked

| # | predicted [VM t1] | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 | bad_bits=0 B/C both ctx | 0/1048576 all arms, both ctx, both runs | held | q-register form is exact; speed is the whole question |
| H2 | B ctx480 0.97-1.08 | run1 coarse contended 1.425 (min-ratio 0.931); run2 fine 0.864 (min-ratio 0.804) | failed | no form of the measurement puts B in range; fine-grain med/min say B intrinsically slower at ctx480 (parity re-stream + strided q/attn_c rows 8 KiB apart vs D's contiguous head pair) |
| H3 | C ctx480 0.95-1.03, B>=C, B-C<=0.05 | run1 C 0.996; run2 C 1.095 paired / med-min parity, B<C by 0.23 paired | failed | token-share without residency (C) is ~parity; adding kv-outer parity order (B) hurts at ctx480 — residency term is negative here, opposite of prediction |
| H4 | B ctx1984 0.98-1.12, gain >= ctx480 | run1 1.542 coarse; run2 1.025 fine, med parity | held (range, fine) | B reaches parity at ctx1984 but no gain; run1 coarse number was contention/order, not residency payoff |
| H5 | A2 0.95-1.05 both ctx | run1 0.976/1.074; run2 1.023/1.026 | held run2, failed run1 ctx1984 | run2 medians usable as contended evidence; run1 ratios not claim-grade |
| H6 | C ctx1984 0.95-1.05, <=B | run1 1.012; run2 1.075, >B | failed | C >= B at both ctx fine-grain; kv-outer parity order never helps B |
| H7 | B fine ctx480 >=1.15 if load>4 | 0.864 at load 7.7-9.1 | failed | run1 B gain was coarse-round order/contention artifact; collapses and reverses under fine grain |
| H8 | D within 0.10 of B ctx480 | D 1.165 paired / med-min parity vs B 0.864 | failed | residency is not the mechanism distinguishing arms; B's parity/token-share layout itself costs ~15-20% at ctx480 vs both A and D |
| H9 | C/A2 0.95-1.05 ctx480 fine | C 1.095 paired (med-min parity), A2 1.023 | failed (C paired), held (A2) | paired medians carry predecessor-warming bias (see confound); med/min parity is the C read |
| H10 | B ctx1984 >= B ctx480 contended | 1.025 >= 0.864 fine; 1.542 >= 1.425 coarse | held | B's deficit shrinks with ctx, but ceiling is parity, not a win |

## Verdict: PARKED, gate not met

Gate was bit-identical AND B paired attn >= 1.05x at ctx480
[VM t1] quiet with min-ratio >= 1.03. Exact: yes. Speed: B is
0.86x fine-grain contended at ctx480 (med and min agree),
~1.03x at ctx1984, and its only >1.05 readings were coarse-
round contended artifacts that reversed under fine grain.
Register budget was not s419's only problem: even at shipped
register pressure, token-share + parity order loses to
head-share (A/D) at ctx480 — strided q/out rows and slab
re-stream per parity cost more than residency saves. Exact
KV-slab reuse is now parked in all three forms (s419 BQ
multi-head, s464 kvouter neutral-quiet, s502 q-register
slower); DEAD-ENDS #14 stands. Reopen only via documented-
order broadcast-GEMM (K transposed, vectorized over
positions), as s419 already stated.

Owed / not claimed: no quiet [VM t1] run was obtained (load
3.6-9.1 all night, absolutes 2-8x s464 quiet). A quiet rerun
of this harness is the only thing that could overturn the
park, and B's fine-grain med/min deficit makes >=1.05 quiet
implausible; D ctx1984 contended 1.27 paired / 1.21 min-ratio
is noted for s464's owed quiet kvouter rerun, not claimed
here (predecessor-warming confound). No engine copy, no
promotion, no shipped dirs touched.
