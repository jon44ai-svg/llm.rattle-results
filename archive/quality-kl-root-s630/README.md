# s630 — KL top-token suppression root isolation [VM t1]

W-next 6/6, branch quill/kl-verify. No promotion, no downloads.
Prior: s430 exact KL(ggml||ours) mean 0.0498 nats, 32 pos
alice.txt 16..47, engine-v19-kvauto `--kv f32` vs ggml b13368
llama-server defaults; s514: top-4 pos = 49.3% of KL mass,
mechanism at pos30/18/26 = ggml top token suppressed in ours
by 1.58/0.58/0.92 nats logprob, pos32 diffuse control.
Lane 08 P8-13 maps s630 here. Question: which numerics
difference is the root — ours-side attention/KV/VNNI, or
ggml-side defaults (KV cache f16, flash-attn auto, batch
matmat prompt path) vs our serial f32-KV score path?

Method: same alice prefix, 8 positions (16,18,20,26,30,32,
40,47 — the 4 outliers + 4 controls), exact full-vocab KL
both directions, top-token logprob gap, top1 flips, top4-share
of the 8 (DEAD-ENDS #30: never trim; report mean+top4+flips).
Ours: candidate copy of shipped engine-v20-vnni + full-logits
`--score` dump patch (s430 transform shape, anchor-asserted,
disjoint dir; shipped source untouched), variants by flag:
attn simd/vnni off (baseline), attn exact, attn w, kv f16,
vnni auto. ggml: local b13368 llama-server `-t 1`, variants:
default (s430 repro), `-ctk f32 -ctv f32`, `--flash-attn off`,
f32-KV+FA-off. Token-id alignment gate first (ggml ids ==
engine prompt_ids). gen_sha gate: pp128/gen128
`6f9867799d6f` on the dump-patched binary (dump is score-only).

## Hypotheses

Written before any s630 run (CLAUDE rule 12). Loadavg is
contended (sibling W-next workers); KL is load-independent,
recorded anyway. All [VM t1], taskset -c 3.

- H1 (root prediction — ggml-side defaults dominate):
  KL(ggml f32-KV+FA-off || ours baseline) mean over 8 pos
  <= 0.50x KL(ggml default || ours baseline). Why: s430
  compared our f32-KV serial score path against ggml server
  defaults (f16 KV cache, FA auto, batched prompt matmat);
  a 0.1-logit-scale divergence with top-token suppression
  is the signature of a precision/path mismatch, and our
  Q8_K activation quantizer is exact vs ggml ref while
  repack/VNNI kernels are bit-identical to our matvec.
  Falsified if ratio > 0.75.
- H2 (ours attention not root): attn exact and attn w each
  move mean KL vs ggml-default by <10% relative to baseline.
  Why: attn modes are bit-identical or near (w = exact dot
  order, SIMD weighted-V) by construction.
- H3 (VNNI identity): vnni auto logits == vnni off logits
  exactly at all 8 pos (KL delta 0, gen_sha unchanged).
  Why: integer S/M exact, epilogue order pinned (s416).
- H4 (KV precision matching): ours `--kv f16` vs ggml
  default has LOWER mean KL than ours f32 vs ggml default
  (matching ggml's f16 KV moves us toward ggml), by >=10%.
  Why: if H1's mechanism is KV precision, the symmetric
  move should also close the gap. (kv f16 gen_sha differs
  by design; quality-only arm.)
- H5 (repro): baseline mean KL over the 8 pos reproduces
  s430's same-position subset within +-15% (v20 numerics ==
  kvauto numerics at gen_sha level). Top-token suppression
  at pos30 >= 1.0 nat reproduces.
- Gate: H5 must hold or the harness is suspect and no root
  claim is made. Root claimed only for a variant moving
  mean KL >=25% with top-token gaps shrinking at >=3 of
  pos18/26/30. If nothing moves >=25%, verdict = root not
  in {attn, KV, FA, VNNI}; next oracle = f32-activation
  matvec / ggml batch-vs-decode path, named as follow-up.

## Results [VM t1] 2026-12-28 (harness.log, results.json)

Candidate gen_sha `6f9867799d6f` pp128/gen128 PASS (dump is
score-only). 8 pos exact full-vocab KL(ggml||ours), loadavg
~2.2-3.3 (KL load-independent). ub1 exploratory arm dropped:
llama-server b13368 asserts `n_outputs_max` at `-b 1 -ub 1`.

| ggml \ ours | baseline simd | attn exact/w | kv f16 | vnni auto |
|---|---:|---:|---:|---:|
| default | 0.1052 | 0.0563 | 0.0512 | 0.1052 |
| f32 KV | 0.1052 | 0.0563 | 0.0512 | 0.1052 |
| FA off | 0.0997 | 0.0526 | 0.0570 | 0.0997 |
| f32 KV + FA off | 0.0445 | **0.0309** | 0.0739 | 0.0445 |

Baseline per-pos KL: pos30 0.319, pos32 0.194, pos18 0.145,
pos26 0.130, controls 0.009-0.022; top4-share 0.936 (of 8),
flips 3/8, ggml-top gaps pos30/18/26 = 1.586/0.581/0.918 —
s430/s514 reproduced exactly (H5). attn exact == attn w
bitwise (max lp diff vs baseline 2.140 both, identical KL):
the weighted-V SIMD is innocent, the QK dot summation order
is the mover. vnni auto == off bitwise (diff 0.0). ggml
f32-KV alone == default bitwise (max lp diff 0.0 — FA path
ignores KV type here); FA-off alone -5%; f32-KV+FA-off
-58% vs baseline pair. Best pair (ggml f32KV+FAoff vs ours
attn exact) KL 0.0309 = 29% of baseline pair, flips 1/8,
gaps pos30/18/26 = 0.458/0.213/0.267.

**Root verdict:** top-token suppression is mostly numerics-
path mismatch, two named halves: (1) ours-side SIMD QK dot
reorder (4-acc chunking + reduce_sum tree vs exact order;
large cancelling QK terms after qk-norm, softmax + 28-layer
compounding) accounts for ~46% of KL at fixed ggml default;
(2) ggml-side flash-attn + f16-KV interaction accounts for
most of the rest at fixed ours baseline. Neither is a
correctness bug vs spec — but our default `--attn simd`
is measurably farther from ggml than `--attn exact/w`, and
s430's 0.0498 was never an apples-to-apples quality number.
Residual 0.0309 best-pair: next suspects ggml batch-matmat
prompt path vs serial decode, activation-quant epilogue
association, rope/norm order — follow-up row, not chased
here. Default-attn flip is a speed/quality decision for
Jon (attn w cost unmeasured here; gen_sha would change),
NOT made in this row. KL gate recommendation: report
mean+top4-share+flips vs ggml f32KV+FAoff with attn mode
named; baseline for that pairing is 0.0445 (simd) /
0.0309 (exact) on these 8 pos — widen before hard-gating.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | ggml f32KV+FAoff KL <=0.50x default pair | 0.0445/0.1052=0.42x | held | ggml defaults were ~58% of the gap; s430 denominator relabelled |
| H2 | attn exact/w move KL <10% | -46% (0.1052->0.0563) | **failed** | ours SIMD QK dot order is a root half; attn w = exact bitwise |
| H3 | vnni auto == off exact | max lp diff 0.0 | held | VNNI innocent in KL |
| H4 | ours kv f16 KL >=10% lower vs ggml default | 0.0512 vs 0.1052 (-51%), gap30 overshoots -0.48 | held direction, mechanism confounded | f16 perturbation moves toward ggml-default but past it at pos30; not a fix |
| H5 | baseline reproduces s430 subset +-15%, gap30>=1.0 | gaps 1.586/0.581/0.918 exact, KLs match s514 | held | harness trusted |
| Gate | root only if >=25% move + gaps shrink >=3 pos | attn exact -46%, gaps shrink 3/3; ggml pair -58% | root claimed (two halves) | follow-up: residual 0.0309, attn-w cost bench, Jon default decision |
