# engine-v19-parload (s218, 2026-12-27)

Combined candidate: engine-v19-topk stack (s189) + s202
parallel load. Six stacked v18 anchor transforms on engine-v17:

| stage | task | change |
|---|---|---|
| engine-v18-i16fix | s181 | i16 reduce wrap fix (exact integer) |
| engine-v18-fusedrope | s146 | fused QK-norm+RoPE+KV append |
| engine-v18-argmax | s153 | fused greedy argmax (Q6 repack) |
| engine-v18-simdquant | s183 | SIMD `quantize_block`, bit-identical |
| engine-v18-topk | s182 | threshold-select top-k sampler |
| engine-v18-parload | s202 | parallel `repack_stream`, `--load-threads` |

`transform.py` executes each sibling dir's own anchor-asserted
transform in order (labels normalised between stages, as in
engine-v19-topk). Parload's anchors — `repack_stream` body, CLI
arg plumbing, weights line — are untouched by stages 1–5, so no
adaptation was needed; every anchor assertion fires. Result:
`engine.rt` 6911 lines, sha256
`110783c59956ca6403141e6de74a0c30d299ba093aa8f9d9beedda1d1d80685f`.
Not stacked: kvf16 (numerics change; engine-v19-kvf16 is that
candidate), guards (s208, separate stack candidate).

## Gates (`gates.txt`) [VM t1/t2/t4 load]

- Zero `simplify` notes in all three builds (`build.log`);
  binary 812,592 B (v19-topk ref 755,944 B, v17 ref 747,656 B
  as built here).
- pp128/gen128 greedy gen_sha **`6f9867799d6f`** at
  `--load-threads` 1, 2 and 4; weights line identical modulo
  `load_threads=` (168 Q4 + 29 Q6, fallback 0, orig
  390,491,136 B, repacked 457,668,608 B) — store byte-identical
  to serial at every thread count.
- Paris correct at auto threads (4): "The capital of France
  is **Paris**."
- Seeded temp/top-k ids identical to fresh v17: (0.7,k20,s42),
  (0.7,k40,s7), (1.0,k5,s123) gen24 at `--load-threads 2`.
  ALL GATES PASS (loadavg ~9.3 during gates).

## Paired load bench (`bench.txt`) [VM t1/t2/t4 load]

Interleaved rotated rounds ×3, gen1, warm cache, CPUs
t1=3, t2=3,1, t4=3,1,2,0. **Severe sibling contention**
(loadavg ~6.4/7.1/6.2; absolutes ~8× the quiet
load_s≈1.21 [VM t1] from perf-loadtime — unquotable). Paired
same-round ratio vs v19-topk serial load is the claim:

| variant | load_s med | paired load | paired repack |
|---|---:|---:|---:|
| v19topk-serial [VM t1] | 10.060 | 1.000 | 1.000 |
| v19parload-t1 [VM t1] | 6.879 | 1.153 [0.64..1.19] | 1.273 |
| v19parload-t2 [VM t2] | 5.900 | **0.692** [0.59..0.71] | 0.774 |
| v19parload-t4 [VM t4] | 4.332 | **0.596** [0.43..0.67] | 0.641 |

Parload gain retained in the v19 stack: t2/t4 cut load to
~0.69×/0.60× serial paired under contention (s202 alone
measured 0.398/0.444 vs v17 under its own contention window —
different window, not directly comparable). t1 pays ~15% for
the fragment concat copy, consistent with s202's ~10%; if
adopted, serial path should skip fragments or accept it.
Quiet-VM paired re-bench (bench-quiet, s185/s214) remains the
adoption gate; promotion is Jon's call, as for v19-topk.

## Reproduce

```sh
bash build.sh                 # transform + build candidate + refs
python3 check.py              # gates + paired load bench
SKIP_BENCH=1 python3 check.py # gates only
```
