# engine-v18-fusedswiglu — s147 fused SwiGLU+quantize (2026-12-27)

**Verdict: built and bit-identical, but do NOT ship as-is.**
The naive fusion regresses in isolation (micro below) and the
engine paired bench under sibling contention (loadavg ~8) is
inconclusive with a negative prefill median. Keep as experiment;
re-bench on a quiet VM before any merge, or drop.

All numbers **[VM t1]** (`taskset -c 3`, unproved Rattle build,
Qwen3-0.6B Q4_K_M). Never compare to another machine.

## What was built

`transform.py` anchor-transforms `../engine-v17/engine.rt`
(6,451 → 6,598 lines):

- Decode `swiglu_quant_fused`: per 256-block, `act=silu(gate)*up`
  (same f32 expression) while tracking `quantize_block`'s signed
  max/amax (first-wins ties), then qs/bsums/d exactly as
  `quantize_block` (bsums accumulated in qs pass) into `acts`;
  `wdown` via `matvec_q_rep`. `ffn%256!=0` keeps v17 path.
- Prefill `swiglu_quant_repack_fused`: same per token/block,
  writes `ActsT` d/bsums/qs directly (no tmp Q8K roundtrip);
  tail lanes zeroed as `quantize_repack`.
- No numerics change: same silu, iscale, `nearest_int`, clamp,
  `d=1/iscale` (perf-q8quant semantics). QuantStats calls/blocks
  unchanged; `stats.ns` now includes the silu pass, so the
  engine `quant` line is not comparable to v17.

## Gates — identity PASS

- Build: zero `simplify` notes (`build.log`); v17 rebuilt
  747,392 B (matches), v18 756,440 B.
- Paris: "The capital of France is **Paris**." (`run_paris.txt`)
- pp128 gen128 `--chunk 128`: gen_sha **`6f9867799d6f`**
  (`run_pp128gen128.txt`), identical to v17.
- Micro memcmp (act, d bits, qs, bsums; incl. zero block):
  PASS decode + prefill (`micro.txt`).

## Why it doesn't win (micro.c, gcc -O3, paired interleaved)

Scalar C translation, ffn=3072, 31 rounds, paired ratios:

| variant | decode | prefill T=32 |
|---|---:|---:|
| v1 naive fused (amax tracked in silu loop, bsums in qs pass, direct ActsT) | 0.65–0.79× | 0.74–0.76× |
| v2 silu untouched + 4-acc amax/sign-scan, bsums in qs pass | 0.68–0.73× | 0.44–0.46× |
| v3 = v2 + pure qs loop, bsums separate (current micro.c) | 0.93–1.06× | 0.47–0.49× |

Mechanism: v17's separate loops autovectorize (silu/exp, amax
reduction, nearest_int qs map); fusing serializes them — amax
dependency chain + branch in the exp loop, bsums accumulation
blocking qs vectorization, and strided ActsT qs stores blocking
the prefill qs compute (v17's tmp-contiguous + scatter is
~2× faster). The traffic fusion saves (act amax re-scan, qs
bsums re-read, tmp roundtrip) is L1-resident and smaller than
the vectorization it destroys. Ceiling was small anyway:
profile2 silu 1.62% + quant_down 1.32% of prefill, silu 0.83%
+ quant share of decode ~0.4% [VM t1].

## Engine paired bench (bench.py/bench.txt) [VM t1]

pp128 gen32 `--chunk 128`, 5 rounds alternating, loadavg
~7.7–8.6 throughout (absolutes ~7.5 pp / ~4 dec tok/s vs
~60/~29 quiet — contention, paired ratios only):
v18 paired pp median **0.926** [0.900, 0.922, 1.478, 0.926,
0.966], paired dec median 1.078 [0.709–1.394]. gen_sha
single-valued `ff4a1374eb22` (gen32) both contenders.
Prefill direction agrees with micro; decode is noise.

## If revisited

Only decode-side, v3-shaped (silu loop untouched, 4-acc amax,
pure qs, separate bsums, contiguous acts) is not ruled out —
micro 0.93–1.06×, ceiling ~0.1% decode. Prefill direct-ActsT
fusion is ruled out; s120 SIMD quantize at the single
`quantize_block` site remains the better lever.
