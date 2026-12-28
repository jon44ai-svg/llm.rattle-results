# bench-s496-swiglu-quant — Fusion SwiGLU quant candidate exact (s496)

Decode-only block-staged SwiGLU+quantize candidate on shipped
`engine-v19-kvauto` (default `--kv f32`), Qwen3-0.6B Q4_K_M,
pp128 gen128 `--prefill orig-drop --chunk 64`, [VM t1]
`taskset -c 3`, rotation-interleaved, 5 rounds x 3 arms.
Disjoint from s495 (gate-up decode) / s497 (residual norm);
prefill untouched (s466 owns prefill staging, speed owed quiet).

Prior art / why this shape: s147 (`engine-v18-fusedswiglu`) naive
fusion (amax tracked in silu loop, bsums in qs pass) regressed
micro decode 0.65-0.79x — ruled out, NOT retested. s466 probed
block-staged fusion on PREFILL only: bit-identical, speed
inconclusive under load. Untested: block-staged DECODE, the
`rmsnorm_quant_fused` shape already shipped for norm+quantize.
Every inner loop stays separate/contiguous; `quantize_block`
(SIMD, s183) byte-for-byte shipped; silu f32 expression/order
per element unchanged.

- `ship`: shipped source unmodified. Decode FFN per layer:
  silu loop over all ffn=3072 writing `act`, then
  `matvec_rep(wdown)` = `quantize_input(act)` (12 blocks) +
  `matvec_q_rep`.
- `dfact`: per 256-block: silu into `act[b*256..(b+1)*256]`,
  immediately `quantize_block(act slice, &mut acts[b])`;
  then `matvec_q_rep(wdown, act, acts)` directly. `act` stays
  filled (scalar fallback safe). Saves act cold re-read by
  quantize (12 KiB/layer, L1/L2-resident) + quantize_input call.
- `dftmp`: per 256-block: silu into contiguous `[f32; 256]`
  stage, `quantize_block(stage, &mut acts[b])`; `act` unwritten
  on the ffn%256==0 path. Saves act dirty write + re-read.
- Fallback ffn%256!=0 (both arms): shipped silu loop fills
  `act`, acts poisoned exactly as `quantize_input` does, no
  stats increment; `matvec_q_rep` rep_kind!=0 is impossible
  there (repack requires cols%256==0, wdown.cols=ffn), so the
  scalar path reads `act`. Real model ffn=3072 takes fused path.
- Stats: calls/blocks identical to shipped; `stats.ns` excludes
  the fused quantize (no per-block clock in hot path, s466
  convention), so engine `quant` ms line is accounting-only,
  not comparable across arms.

Exactness argument: identical silu values into identical
`quantize_block`, identical acts indices => acts bit-identical
=> down matvec + gen ids bit-identical.

## Hypotheses

Written before any s496 build/run (Jon rule 12):

- H1 identity [VM t1]: gen_sha `6f9867799d6f` (pp128 gen128
  shipped pin) for every arm/run; quant calls/blocks identical
  across arms. Why: exactness argument above; only loop
  staging + call structure changes.
- H2 dfact speed [VM t1]: paired decode vs ship median
  0.998-1.004. Why: ceiling small — s147 profile silu 0.83% +
  quant share ~0.4% of decode, fusion saves only the act
  re-read fraction (L1-resident); block staging keeps silu /
  quantize loops in shipped vectorizable shapes, so no
  s147-style regression, but 256-element silu loop restarts
  (12/layer) may cost a little. Candidate gate: paired median
  >= 1.003 AND >= 4/5 rounds > 1.0; below that not worth a
  shipped-engine change (ceiling ~0.1-0.3%).
- H3 dftmp speed [VM t1]: paired decode vs ship median
  0.998-1.005, and dftmp >= dfact - 0.002. Why: dftmp also
  removes the act dirty write; if dftmp << dfact, tmp-array
  codegen, not traffic, is the term that matters. Same gate.
- H4 prefill [VM t1]: paired pp vs ship within 0.98-1.02.
  Why: prefill code untouched; deviation is contention noise.
- H5 load [VM t1]: if loadavg 1m >= 2.0 during rounds,
  absolutes are steal-affected, paired ratios only; if paired
  decode spread (max-min) > 0.02, the sub-0.5% effect is
  inconclusive, candidate gate cannot pass on this evidence.
  Abort rule: after round 2, if spread > 0.05 and load1m > 3,
  stop (remaining rounds cannot change verdict, only steal
  sibling CPU; s466 precedent), exactness from completed runs.

## Hypotheses checked

Deviation disclosed: H5 abort fired after round 2 of 5
(spreads 0.519/0.306 > 0.05, load1m 6.33 > 3). Absolutes
steal-affected throughout: tg 3.90-7.51, pp 8.95-17.29
[VM t1] vs ~30/65 quiet (bench-fair6), ~5-7x steal even
while load1m read 0.78-1.81 early (sibling/hypervisor steal
not visible in loadavg). Completed 6 runs, all rc=0.
Evidence: `results.json`, `summary.txt`, `run_*.txt`,
`run.log`, `build.log` (exactly one known simplify note per
binary; ship 870,336 B, dfact 874,552 B, dftmp 874,576 B).
Variant diff vs shipped is only the added fused fn +
call-site replacement (anchor-asserted `transform.py`,
prefill silu block asserted untouched).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha `6f9867799d6f` all arms; quant calls/blocks equal | `6f9867799d6f` 6/6 runs gen128; quant 28688/200432 identical all arms | held | decode block-staged fusion (both stagings) bit-identical to shipped; exactness gate passes |
| H2 | dfact paired tg 0.998-1.004; gate >=1.003 + >=4/5 rounds | paired [1.6689, 1.1497] median 1.4093, spread 0.5192 | inconclusive | spread >> 0.02 H5 line; no speed claim, candidate gate not met on this evidence |
| H3 | dftmp paired tg 0.998-1.005, >= dfact-0.002 | paired [1.2956, 0.9898] median 1.1427, spread 0.3058 | inconclusive | same contention; dfact-vs-dftmp ordering unmeasured, traffic-vs-codegen unresolved |
| H4 | paired pp 0.98-1.02 (prefill untouched) | dfact pp [0.8181, 1.0748], dftmp [1.5804, 0.9795] | inconclusive | pp noise alone spans 0.82-1.58; confirms contention, no pp claim |
| H5 | load>=2 paired only; spread>0.02 inconclusive; abort r2 if spread>0.05 + load>3 | load1m 0.78-6.33, spreads 0.31-0.52, abort fired | held | absolutes not quotable; speed inconclusive per pre-registered rule |

Verdict: **exact, speed unknown — do not ship, do not drop.**
Both decode stagings are bit-identical to shipped
`engine-v19-kvauto` at pp128 gen128 (s147 naive shape's
exactness also held; its failure was speed). Whether block
staging preserves shipped-loop vectorization on decode is
precisely what contention hid. Owed quiet rerun, unchanged
pre-registered plan: `bash bench-s496-swiglu-quant/build.sh
&& python3 bench-s496-swiglu-quant/run.py 5` at loadavg 1m
< 1.5 AND ship tg >= 25 [VM t1] (absolutes check added:
loadavg alone missed 5-7x steal here); candidate gate stays
paired median >= 1.003 AND >= 4/5 rounds > 1.0, else drop
(ceiling ~0.1-0.3% decode does not justify churn below
that). Combine with s466 prefill quiet rerun in same window
if promoting a both-paths candidate. No promotion, no
shipped-source change in this row.
