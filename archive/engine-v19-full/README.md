# engine-v19-full (s222, 2026-12-27)

Full candidate stack: engine-v19-topk (s189) + s208 P0 guards
+ s202 parallel load. The single dir that combines every
bit-identical v19 component; promotion is Jon's call, gated on
the quiet paired run (bench-quiet, s185/s214), which must price
the guard finite loop and parload t1 concat vs plain v19-topk.

| stage | task | change |
|---|---|---|
| engine-v18-i16fix | s181 | i16 reduce wrap fix (exact integer) |
| engine-v18-fusedrope | s146 | fused QK-norm+RoPE+KV append |
| engine-v18-argmax | s153 | fused greedy argmax (Q6 repack) |
| engine-v18-simdquant | s183 | SIMD `quantize_block`, bit-identical |
| engine-v18-topk | s182 | threshold-select top-k sampler |
| engine-v18-parload | s202 | parallel `repack_stream`, `--load-threads` |
| guards (apply_guards) | s208/s217 | P0 #1–#5 extreme guards, fail loudly |

`transform.py` executes the six sibling anchor transforms in
order (labels normalised between stages, as in
engine-v19-parload), then applies
`engine-v19-guards/transform.py`'s `apply_guards` — anchors
already adapted to simdquant/topk/fusedrope; parload touches
only `repack_stream`/CLI/weights line, no guard site, so no
new adaptation. Every anchor assertion fires. Result:
`engine.rt` 6972 lines, sha256
`b47d25ec0aafba93f0882a5a20a185028bf9a443a0897b0e634272dda03d68fb`,
deterministic across runs; `tools/check_transforms.py` 17/17
including this dir. Not stacked: kvf16 (numerics change;
engine-v19-kvf16 is that candidate).

## Gates (`gates.txt`, `test_guards.txt`) [VM t1/t2/t4 load]

- Build (`build.log`): unproved -O3, pinned compiler
  01736db1, zero `simplify` notes; binary 808,376 B
  (v19-parload 812,592 B, v19-guards 751,856 B, v17 ref
  747,656 B as built here).
- Guard tests: actual SIMD `quantize_block` + guard code
  extracted from generated `engine.rt`, 13 process cases —
  normal/zero/amax exactly 2^-121/denom/ss pass; quantize
  NaN/inf/tiny, denom 0/NaN/inf, ss inf/NaN reject with
  `error: guard: …`; CLI `--temp nan` rejects loudly.
  ALL PASS.
- Identity vs fresh-built v17 (`check.py`): pp128/gen128
  greedy gen_sha **`6f9867799d6f`** at `--load-threads`
  1/2/4, weights line identical modulo `load_threads=`
  (168 Q4 + 29 Q6, fallback 0, repacked 457,668,608 B);
  Paris correct at auto threads; seeded temp/top-k ids
  identical to v17 (0.7/k20/s42, 0.7/k40/s7, 1.0/k5/s123,
  edge 0.9/k1/s99 gen24 at `--load-threads 2`).
  ALL GATES PASS (see gates.txt loadavg — identity gates
  are contention-proof; no speed claim made here).

Component evidence carries over, not re-measured: top-k
paired temp decode 1.72–2.76× (s182/s193), parload paired
warm load 0.60–0.69× in-stack (s218; t1 ~1.15× concat),
guard cost unmeasured (s217). Quiet paired re-bench of
this dir vs v17/v19-topk is the adoption gate; notebook
candidate list (rule 11) should gain this dir when promoted.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s222
python3 check.py  # identity gates vs v17 ref [VM t1/t2/t4 load]
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3).
