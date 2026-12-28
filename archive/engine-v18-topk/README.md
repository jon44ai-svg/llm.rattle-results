# engine-v18-topk — s182 threshold-select top-k integration (2026-12-27)

engine-v17 + anchor-asserted `transform.py` integrating
perf-topk (s154) threshold-select into `sample_token`:
`temp > 0 && 0 < top_k <= 256` now selects the exact top-k in
one masked scan — stable insertion-sort the first k
generatable, cache the k-th value as threshold, insert only
on strict `>` (ties keep ascending id), reusing
`cand_id`/`cand_val` as fixed-k buffers. Replaces collecting
~151.6k candidates + full merge-sort (+2 aux allocs) to keep
k. Order contract (desc logit, ties asc id), softmax denom,
seeded RNG and cumulative walk untouched ⇒ seeded ids
identical to v17. `want_top5` on this path selects
`max(top_k, 5)` and fills top5 from the selection, dropping
the separate top-5 scan. Greedy, `top_k == 0` (full softmax)
and `top_k > 256` (unmeasured large-k; threshold worst case
O(N·k) shifts) keep the v17 paths; generatable count ≤ k
degenerates to sort-all, same as v17 (no count precompute
needed).

Build: `bash build.sh` (unproved `-O3`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`);
engine.rt 6,532 lines sha256 `aa02988f8ac9…`; binary
747,656 B (v17 747,392 B). Model sha256 `ac2d9771…`.

## Gates — PASS (`check.py` → `gates.txt`, vs fresh-built v17)

- **Simplify: zero notes** in `build.log`.
- **Paris**: "The capital of France is **Paris**."
- **Greedy gen_sha**: pp128 gen128 `6f9867799d6f`, ids
  identical to v17.
- **Seeded temp/top-k ids identical to v17**: 3 prompts ×
  (0.7,k20,seed42)/(0.7,k40,seed7)/(1.0,k5,seed123) gen24;
  edges k=1, k=300 (fallback), k=0 (full softmax) gen16;
  `--debug` k=3 gen8 top5 lines identical (sel_k=5 fill).
  Bench runs additionally assert identical gen64 ids at
  temp 0.7 seed 42 k20 (`b7b8190e88a3`) / k40
  (`9a53b78eec31`) every round.

## Bench [VM t1] paired temp decode — ~1.7–2.1×

`ROUNDS=3 python3 bench.py` (`bench.txt`), pp128 gen64
`--temp 0.7 --seed 42`, `taskset -c 3`, order rotates.
**Heavy sibling contention** (loadavg 3.4–4.9 at round
starts, 9.0 at end; decode absolutes 1.6–7.7 tok/s vs ~28–30
quiet [VM t1]) — paired same-round ratios are the claim,
absolutes are not quotable:

| config | v17 dec med | v18 dec med | paired_dec median [ratios] | paired_pp control median |
|---|---:|---:|---|---:|
| k=20 | 4.31 | 7.63 | **1.729** [1.770, 1.729, 1.725] | 1.014 |
| k=40 | 3.48 | 7.23 | **2.078** [2.078, 1.733, 4.153] | 0.986 |

k=20 ratios are tight across all 3 rounds; k=40 round 3
ratio is inflated by a v17 contention collapse (dec
1.57 tok/s [VM t1]), rounds 1–2 give 1.73–2.08×. Prefill
(same code) paired medians ~1.0 confirm the decode gain is
the sampler, restoring temp decode toward greedy-class
speed as perf-topk predicted (~2.0–2.6× quiet; re-bench
quiet for the absolute temp tok/s). Greedy unchanged by
construction (SIMD argmax path untouched).
