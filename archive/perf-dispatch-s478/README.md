# perf-dispatch-s478 — decode dispatch overhead profile (s478, 2026-12-28)

Foreign-C micro spike + audit only; shipped
`engine-v19-kvauto` and candidate `engine-v19-kvauto-decode2`
untouched, nothing integrated, no promotion (Jon's call).
Disjoint dir on `quill/s478`. No downloads, no VNNI, no
Qwen 3.5/3.8/4. All numbers [VM t1], CPU-time
(`CLOCK_THREAD_CPUTIME_ID`, excludes steal/descheduling
under wave17 sibling load), `taskset -c 3`.

## Audit: what dispatch a greedy decode step actually does

Qwen3-0.6B Q4_K_M config (bench-decode2 verify log):
H=1024 L=28 NQ=16 NKV=8 D=128 I=3072 V=151936 tied;
repack q4_tensors=168 (=6/layer) q6_tensors=29
(=1/layer + tied emb/out) fallback=0. Per greedy decode
step (fused argmax path, default `--kv f32`, attn=simd):

| dispatch site | count/step | form |
|---|---:|---|
| `matvec_q_rep` (q,k,v,wo,gate,up,down x28) | 196 | 2 len asserts + `rep_kind==1/==2` if/else + acts assert + `store.q4/q6[rep_idx]` index + direct call. Kind sequence identical every step (6 Q4 + 1 Q6 per layer) => branch-predictor friendly |
| `matvec_rep` wrapper (wo,down x28) | 56 | extra call layer into `quantize_input` + `matvec_q_rep` |
| `quantize_input` (wo,down) | 56 | `cols%256` branch + assert + `Instant::now()`/`elapsed()` pair (quant stats) |
| `rmsnorm_quant_fused` (2/layer + final) | 57 calls, 228 blocks | `n%256` branch + assert; per 256-block `Instant` pair around `quantize_block` (4 blocks/call at H=1024) |
| `qk_norm_rope_kv` | 28 | `d!=128` branch once; `kv_f16` branch per 16-lane chunk inside (8 kv heads x 4 chunks = 32/layer, same outcome all step) |
| attn dispatch | 28 | `attn_mode!=2 && d==128`, `kv_f16`, `attn_mode==1` arg |
| `embed_any` | 1 | `rep_kind==2` branch |
| fused-argmax select | 1 | `temp<=0 && !debug && !score && rep_kind==2`; logits bypass `matvec_q_rep` entirely (direct `argmax_r32_q6` call) |
| step timer + `println!` | 1 + 1 | `Instant` pair; one formatted step line/step (I/O, not dispatch; noted, not priced here) |

Totals: 196 matvec dispatches, 284 quant-stats `Instant`
pairs (56 + 228) + 1 step pair, ~58 misc mode branches
(attn/qk/embed/fused), 896 in-loop `kv_f16` chunk branches
(all same-outcome). No function pointers, no match tables,
no per-row/per-element type dispatch on the repacked path
(`matvec_q`'s per-row `type_id` branch and `embed_row`'s
per-col branch are fallback-only, fallback=0 here).

Shipped vs decode2: `diff engine-v19-kvauto/engine.rt
engine-v19-kvauto-decode2/engine.rt` touches only the
`q6_t_r32` and `q4_sm_nib64` kernel bodies (slice-hoist /
k-unroll, s413/s414); zero dispatch, wrapper, timing or
branch lines differ. Dispatch overhead is therefore
identical in both by construction; any dispatch saving
applies equally and cannot explain or widen the decode2
+6.39% paired decode gap (bench-decode2).

## Micro design (`dispatch.c`)

One simulated step = 196 matvec dispatches in the real
kind pattern (per layer 6x kind1 + 1x kind2, sequential
rep_idx), stub kernels `q4_stub`/`q6_stub`/`fb_stub`
(noinline, identical body: touch rep fields, accumulate
a checksum term common to all variants — dilution is
labelled, absolute us/step delta is the translation
input). Variants:

- `cur`: descriptor {rows,cols,kind,rep_idx}, len asserts,
  kind if/else, store index, direct stub call (engine form).
- `curAA`: A/A control, identical to `cur`.
- `preresolved`: descriptor {fn ptr, rep ptr, rows, cols}
  resolved once at load; same len asserts, indirect call,
  no kind branch / store index (the realistic candidate).
- `nodispatch`: stub body inlined in the loop over rep
  ptrs (upper bound: no call, no branch, no index).
- `shuffled`: `cur` with kind order shuffled (fixed seed,
  same 168/28 counts) — branch-predictor stress bound,
  not engine-realistic.
- `clock284`: 284 `clock_gettime(CLOCK_MONOTONIC)` pairs
  with elapsed accumulate (quant-stats `Instant` model;
  Rattle `Instant` lowering assumed monotonic clock) vs
  `clock1` (1 pair/step, counters kept) and `clock0`.
- `misc58`: 58 mode branches with stub calls
  (attn/qk/embed/fused shape).

Exactness: every variant must return the identical
checksum. Timing: rounds interleaved/rotated, median
per-step us, paired per-round ratios vs `cur`.

## Hypotheses (written before runs, rule 12)

- H1 (shipped==decode2 dispatch): diff audit above holds —
  0 dispatch lines differ; counts 196/56/284/58 per step
  as tabled. Why: decode2 is kernel-body-only (s413/s414).
- H2 (matvec dispatch price): `cur - nodispatch`
  [VM t1, CPU-time] = 0.5-5 us/step (196 x ~3-25 ns for
  predicted branch + index + call). Against a ~31 ms
  decode step (bench-decode2 shipped 31.90 / decode2
  33.74 tok/s) that is <0.02% of decode.
- H3 (preresolved candidate): saves 30-70% of the H2
  delta, absolute <3 us/step, decode gain <0.01% — below
  a 1.01 integration gate (~310 us/step) by >100x.
  Predicted verdict: bundle-only at most.
- H4 (quant-stats clock pairs): `clock284 - clock0`
  [VM t1, CPU-time] = 3-15 us/step (284 x ~10-50 ns/pair
  vDSO), i.e. larger than matvec dispatch (H2) but still
  <0.05% of decode. Removing per-block timing (keep
  calls/blocks counters, or 1 pair/step) is the biggest
  dispatch-adjacent saving available and still bundle-only.
- H5 (predictor): `shuffled - cur` >= 0.5 us/step
  [VM t1, CPU-time] — the repeating kind sequence is
  already predictor-resident; dispatch cost in-engine is
  the predictable floor, not the shuffled bound.
- H6 (noise/exactness): `curAA/cur` paired median within
  0.98-1.02 [VM t1, CPU-time]; all variant checksums
  identical. Per-round range may exceed +-5% under
  sibling load; component deltas inside A/A spread are
  inconclusive, not wins.

Gate: an integration claim needs total removable overhead
(preresolved + clock-pair removal + misc) >= 1% of decode
(~310 us/step). H2-H4 predict it fails by >20x; then the
row closes as priced-null with preresolved descriptors +
per-block-timing removal recorded as bundle-only exact
cleanups. If clock pairs price >100 us/step, escalate
instead (that would contradict the vDSO assumption).

## Hypotheses checked (2026-12-28, `run.txt`, 2 runs)

Loadavg 8.1-9.8 (wave17 siblings); CPU-time timing held
medians stable across runs (cur 0.363/0.364 us/step).
Paired range endpoints in `run.txt` have a printf
evaluation-order cosmetic flaw (median sorts in place);
medians are the quoted numbers.

Medians [VM t1, CPU-time] us/step: cur 0.363/0.364,
curAA 0.357/0.355, preresolved 0.614/0.606,
nodispatch 0.123/0.123, shuffled 0.384/0.382,
misc58 0.104/0.103, clock284 17.372/17.327,
clock1 0.059/0.057, clock0 ~0.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | 0 dispatch lines differ shipped vs decode2; 196/56/284/58 counts | diff = q6_t_r32 + q4_sm_nib64 bodies only; counts from source audit + q4=168/q6=29/fallback=0 verify log | held |
| H2 | cur-nodispatch 0.5-5 us/step, <0.02% decode | paired median 0.240/0.243 us/step = 1.2 ns/dispatch, 0.0008% of 31 ms step | failed low (cheaper than predicted); conclusion stronger |
| H3 | preresolved saves 30-70% of H2, <3 us/step | preresolved is SLOWER: paired ratio 1.70/1.67 vs cur, +0.247/+0.241 us/step (indirect call + wider descriptor loses to predicted kind branch + direct call) | failed direction — candidate is an anti-win, do not bundle |
| H4 | clock284-clock0 3-15 us/step, > H2, <0.05% decode | 17.37/17.33 us/step = 61 ns/pair, 0.056% of decode; 72x the matvec dispatch delta | failed high (above range); still bundle-only, no escalation (<<100 us line) |
| H5 | shuffled-cur >= 0.5 us/step | +0.019/+0.019 us/step paired (shuffled still 86% kind1, predictor mostly right) | failed magnitude, direction held; in-engine sequence is at the predictable floor |
| H6 | curAA/cur 0.98-1.02; checksums identical | 0.998/0.982 paired median; all exact MATCH, misc58=58 | held |

Caveats: stub kernels and descriptors are L1-hot in the
micro; in-engine descriptors/rep structs are colder
(weight streaming evicts between steps). Even a 10x
cold-cache multiplier on the H2 delta is 2.4 us/step
(0.008% decode) — the verdict does not move. Clock pairs
are modelled as `clock_gettime(CLOCK_MONOTONIC)`; Rattle
`Instant` lowering may differ, and in-engine pairs are
interleaved with ~1 us quantize_block work, so 17.4
us/step is a model price, not an in-engine measurement.
The per-step `println!` was noted in the audit, not priced.

## Verdict

Decode dispatch is priced null in both shipped and
decode2 (identical code): matvec kind-branch/index/call
= 0.24 us/step, misc mode branches 0.10 us/step total,
and the only dispatch-adjacent item with any size is
quant-stats timing: 284 `Instant` pairs/step modelled at
17.4 us/step = 0.056% of decode [VM t1]. Total removable
upper bound (nodispatch + misc58 + clock284->clock1)
~= 17.7 us/step, ~17x below the 1.01 gate (~310 us/step).
**No integration claim.** Two bundle-only notes if the
area is touched for other reasons: (1) drop per-block
`Instant` pairs in `rmsnorm_quant_fused`/`quantize_input`
(keep calls/blocks counters, or time once per step) —
exact, saves the modelled ~17 us/step; (2) do NOT
preresolve matvec descriptors into function pointers —
measured 1.7x slower than the current kind branch.
Dispatch cannot explain or widen the decode2 gap.
