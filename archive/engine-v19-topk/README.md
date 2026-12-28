# engine-v19-topk (s189)

Combined candidate: engine-v17 + five stacked v18 anchor
transforms. No `engine-v19/` existed in main, so this dir is the
stack (s184's v19-without-topk was still in flight; this includes
topk, hence the `-topk` suffix).

| stage | task | change |
|---|---|---|
| engine-v18-i16fix | s181 | i16 reduce wrap fix (exact integer) |
| engine-v18-fusedrope | s146 | fused QK-norm+RoPE+KV append |
| engine-v18-argmax | s153 | fused greedy argmax (Q6 repack) |
| engine-v18-simdquant | s183 | SIMD `quantize_block`, bit-identical |
| engine-v18-topk | s182 | threshold-select top-k sampler |

`transform.py` executes each sibling dir's own anchor-asserted
transform in order, redirecting its input/output to a stage file,
so every anchor assertion still fires. Between stages only
labelling is normalized back to the v17 form (banner,
`engine_v18*` names, `// Base:` header prefix) because each stage
asserts the v17 label. Result: `engine.rt` 6770 lines,
sha256 `52bee7fe97dd98139dca79bd702f675b15dfe781489909ca0628ab1d67245a73`.
Not stacked: kvf16 (numerics change, quality gate owed, s149/s188),
fusedgateup/fusedswiglu (no gain / do-not-ship), ppl (tool).

## Gates (`gates.txt`, vs fresh-built v17) [VM t1]

- Zero `simplify` notes in both builds (`build.log`); binary
  755,944 B (v17 ref 747,656 B as built here).
- Paris greedy correct, ids identical: "The capital of France
  is **Paris**."
- pp128/gen128 greedy gen_sha **`6f9867799d6f`**, ids identical.
- Seeded temp/top-k ids identical to v17: 3 prompts ×
  (0.7,k20,s42)/(0.7,k40,s7)/(1.0,k5,s123) gen24; edges k=1,
  k=300 fallback, k=0 full-softmax; `--debug` k=3 top5+gen
  identical. ALL GATES PASS (loadavg ~7.4 during gates).

## Paired bench (`bench.txt`) [VM t1]

pp128/gen64, 3 interleaved rounds, order rotates, taskset -c 3,
loadavg ~2.4–2.9 (sibling contention; absolutes not quotable,
paired same-round ratios are the claim). Gen ids identical in
every run (greedy sha `ce659502ff46`, temp sha `9a53b78eec31`).

- temp0.7/top-k40 decode: paired median **1.667×**
  [1.602, 2.333, 1.667] vs v17 — the s182 top-k gain, retained
  in the stack. Paired pp median 1.081 [0.898–1.153] (control,
  noise).
- greedy decode: paired median 0.932 [0.831–1.011], pp 1.074
  [0.955–1.224] — both straddle 1.0 with pp control swinging as
  much; **no greedy speed claim** from this run. The non-topk
  stages' ceilings were each ≲1.6% (see sibling READMEs), below
  this noise floor; quiet-VM paired re-bench (bench-quiet, s185)
  is the adoption gate for any greedy number.

## Reproduce

```sh
bash build.sh        # transform + build v19-topk and v17 ref
python3 check.py     # gates vs v17 ref
python3 bench.py     # paired bench [VM t1], ROUNDS env
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle` (unproved
-O3). Promotion to shipped engine is Jon's call; notebook
candidate list (rule 11) should gain this dir when promoted.
