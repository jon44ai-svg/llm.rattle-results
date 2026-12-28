# perf-fusedqkv — s143: fused QKV matvec is already single-pass (2026-12-27)

Verdict: **do not build engine-v18-fusedqkv.** In engine-v17 the
Q/K/V projections already share one quantization and each weight
byte is read exactly once, in both decode and prefill. The only
things a fused loop could remove are 2 function calls/layer and
L1-resident activation re-reads — ceiling ≈0.03% of a decode
step [VM t1] arithmetic below. Numerics untouched (no code
change), so gen_sha `6f9867799d6f` / Paris QA are trivially
preserved; no bench was run because there is no variant to bench.

## What v17 already does

Decode (`engine-v17/engine.rt`, layer loop): one
`rmsnorm_quant_fused(...)` produces `acts` (4 × Q8K = 1,168 B for
cols=1024), then

```
matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);
matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);
matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);
```

Prefill: one `quantize_repack(&hn_c, ...)` into `at`, then three
`matmat_any(..., lw.wq/wk/wv, &at, ...)` + `transpose_rt` each.
So the classic fusion wins are already taken: activation
quantized once (profile2 quant_qkv = 0.41% of prefill, shared),
no weight is re-read (Q/K/V are disjoint tensors), outputs go to
disjoint buffers. "Single weight pass" is already literally true:
76.84 MB/step of repacked QKV weights (Q 34.87 + K 17.43 +
V 24.54 MB; Q 2048×1024 Q4_K, K 1024×1024 Q4_K, V 1024×1024
14×Q4_K + 14×Q6_K) streamed once each. Interleaving row-groups
across the three tensors changes only the order those bytes are
visited, not the count.

## Ceiling arithmetic (`analysis.py`, reproducible)

- profile2 [VM t1]: mv_q 8.44% + mv_k 4.42% + mv_v 4.21% =
  **17.07% of decode** (5.69 ms/step, 203 µs/layer); prefill
  mm_q 9.94% + mm_k 4.85% + mm_v 5.94% = **20.73%**. That time
  is MACs + compulsory weight traffic — fusion removes neither.
- Removable: activation re-reads. `acts` is 1,168 B, re-read per
  row-group (32+16+16 = 64 groups/layer) = 74.8 KB/layer, all
  L1-resident. At s118 L1 triad 227.02 GB/s [VM t1] that is
  0.33 µs/layer = **0.16% of QKV time, 0.028% of a decode step**
  — and interleaving wouldn't even remove it (each group still
  needs the full activation; only register-blocking across
  groups could, which the 64-row SIMD kernel already amortizes
  over 64 rows).
- Removable: 2 calls + asserts/layer = 56 calls/step, nanoseconds
  each against a 33 ms step. Prefill `transpose_rt` (2.01% for
  all roles) also survives fusion: q/k/v destinations differ.
- The Q4 decode kernel is op-bound, not bandwidth-bound
  (profile2: Q4 at 12.6 GB/s vs s118 DRAM triad 38.10 GB/s
  [VM t1]), so better stream interleaving/MLP has nothing to
  unlock; V is Q6_K in half the layers, so a fused loop still
  dispatches two kernels/layouts.

Same argument applies to gate+up (24.72% of decode): already
one quantization, disjoint weights, ~0 fusion ceiling. The real
lever on all of these is per-element kernel cost (s121/s122
VNNI path, s133 dispatch), not loop fusion.

## When to revisit

- Threaded decode: one parallel dispatch for QKV instead of
  three could save per-matvec sync (perf-threads found sync
  expensive on this VM) — that is a threading change, not a
  single-thread fusion, and belongs with the threaded engine.
- If a future model shares/duplicates QKV weights, or cols grow
  enough that `acts` leaves L1 (cols ≳ 16k), re-run
  `analysis.py` with the new shapes.
