# bench-s497-residnorm — fusion residual+norm candidate (s497)

Shipped engine `engine-v19-kvauto` (default `--kv f32`), Qwen3-0.6B
Q4_K_M, [VM t1] `taskset -c 3`, rotation-interleaved same session.
Decode only; prefill source untouched (control).

Shipped decode per layer does two standalone scalar residual passes
over h=1024, each immediately followed by `rmsnorm_quant_fused`
(scalar ss pass over the just-written x, then hn+quantize blocks):

1. `x[i] += proj[i]` (attn wo out) -> `rmsnorm_quant_fused(x, ffn_norm)`
2. `x[i] += proj[i]` (ffn down out) -> next layer
   `rmsnorm_quant_fused(x, attn_norm)`, or `output_norm` after the
   last layer.

Candidate fuses each residual add into the following norm's ss pass
(new `rmsnorm_quant_fused_resid`): x updated in place, ss accumulated
over updated x in the same ascending order, rest of the norm
(guard, inv, hn blocks, `quantize_block`, stats) byte-for-byte the
shipped body. Site 2 defers the down-residual: layer li>0 attn_norm
consumes `proj` left by layer li-1's down matvec (nothing touches
`proj` in between); after the loop `output_norm` consumes it; the
`!need_logits` fallback keeps the plain add so x state is exact on
every path; layers==0 keeps plain output norm. First-layer attn_norm
stays plain (embedding, no residual pending).

Arms:

- `ship`: shipped source unmodified.
- `fscal`: scalar fused loop `x[i] += proj[i]; ss += x[i]*x[i];`
- `fsimd`: per 16-block SIMD `x = x + proj` store, then scalar ss
  over that block (exact ss order kept; add stays vectorized).
  Scalar tail for n%16.

Exactness argument: per element the same f32 add (SIMD lane add is
the same IEEE op), ss same order/association, same inv/hn/quantize
inputs => acts bit-identical => gen ids bit-identical. No FMA
introduced by source; compiler contraction would have applied
equally to shipped ss/hn expressions.

Workloads: identity pp128 gen32 (pin `ff4a1374eb22`, s466) 1 run/arm;
perf ids8 (first 8 of ids_pp128) gen128, 5 rounds x 3 arms rotation,
decode tok/s primary, prefill tok/s control. `--prefill orig-drop
--chunk 64` as s466. Wave21 siblings share this VM: loadavg quoted,
paired ratios only if contended.

## Hypotheses

Written before any s497 build/run (Jon rule 12):

- H1 identity [VM t1]: pp128 gen32 gen_sha `ff4a1374eb22` every arm;
  ids8 gen128 a single gen_sha across all arms/rounds; quant
  calls/blocks identical across arms within a workload. Why:
  exactness argument above; only loop staging changes.
- H2 fscal decode [VM t1]: ids8 gen128 paired tg vs ship median
  0.995–1.008. Why: ceiling small — removes 2 passes x 1024 x 28
  layers = 57k scalar iterations/token (~0.2–0.5% of a ~33 ms
  quiet decode step, x/proj L1-resident), but the shipped residual
  loop may already autovectorize while fscal loads proj + stores x
  inside the scalar ss reduction, which can eat the saving.
  Ship-candidate gate: paired median >= 1.005 AND >= 4/5 rounds
  > 1.0; below that not worth shipped-engine churn.
- H3 fsimd decode [VM t1]: paired tg vs ship median 0.998–1.010,
  and fsimd >= fscal - 0.002. Why: same pass removal as fscal but
  the add keeps its vector shape; ss reads the just-stored block
  from L1. Same ship gate as H2.
- H4 prefill control [VM t1]: paired pp vs ship median within
  0.97–1.03 both arms (ids8 pp is 8 tokens, noise-dominated).
  Why: prefill source untouched; deviation is contention/codegen
  layout, not the fusion.
- H5 load [VM t1]: if loadavg 1m >= 2.0 during rounds, absolutes
  are steal-affected, paired ratios only; if paired tg spread
  (max-min) > 0.02, a sub-1% effect is inconclusive, not claimed
  either way (s466 H6 rule).

## Hypotheses checked

Full pre-registered plan ran: 18 runs, all rc=0 (pp128 gen32 x3
arms + ids8 gen128 5 rounds x3 arms). But wave21 siblings saturated
the 4-vCPU VM: loadavg 1m 0.56 -> 8.39 across runs, ship decode
median 5.88 tok/s vs ~30.55 quiet bench-fair6 [VM t1] (~5x steal).
Evidence: `results.json`, `summary.txt`, `run.log`, `run_*.txt`,
`build.log` (exactly one known simplify note per binary; ship
870,336 B, fscal/fsimd 874,648 B; candidate source sha fscal
`599db9869b67`, fsimd `ae8d0f5a1702`, ship `544fb7dfb174`).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | pp128 gen_sha `ff4a1374eb22` all arms; ids8 single sha; quant equal | pp128 `ff4a1374eb22` 3/3; ids8 gen128 `ca809844cac5` 15/15; quant 17840/124784 (pp128) and 15248/106352 (ids8) identical all arms | held | both fusion shapes bit-identical to shipped incl. deferred down-residual across layers + output_norm; exactness gate passes |
| H2 | fscal paired tg 0.995–1.008; ship gate >=1.005 + >=4/5 rounds | paired tg [0.7785, 0.6956, 0.9079, 0.7781, 0.8501], median 0.7785, 0/5 >1 | inconclusive | spread 0.2123 >> 0.02 H5 line; no speed claim, ship gate not met on this evidence |
| H3 | fsimd paired tg 0.998–1.010, >= fscal-0.002 | paired tg [0.7031, 0.699, 0.9015, 1.0675, 1.0431], median 0.9015, 2/5 >1; fsimd/fscal paired median 1.0049 | inconclusive | spread 0.3685 >> 0.02; ordering vs fscal flips by round |
| H4 | paired pp within 0.97–1.03 (control) | fscal pp paired median 0.6273 spread 0.4744; fsimd 0.7729 spread 0.5044 | failed | untouched-prefill control deviates as much as decode => contention, not fusion, dominates every ratio here |
| H5 | load >=2.0 => paired only; spread >0.02 => sub-1% inconclusive | loadavg 1m up to 8.39; tg spreads 0.21/0.37 | held | absolutes not quotable; speed declared inconclusive per pre-registered rule |

Verdict: **exact, speed unknown — do not ship, do not drop.**
Residual+norm fusion (both stagings, incl. deferring the down
residual into the next layer's attn_norm) is bit-identical to
shipped `engine-v19-kvauto`. Ceiling was only ~0.2–0.5% of decode,
far below this session's noise. Owed quiet rerun, unchanged plan:
`bash bench-s497-residnorm/build.sh && python3
bench-s497-residnorm/run.py 5` at loadavg 1m < 1.5 [VM t1];
ship-candidate gate stays paired median >= 1.005 AND >= 4/5 rounds
> 1.0 for an arm, else drop the fusion. No promotion, no
shipped-source change in this row.
