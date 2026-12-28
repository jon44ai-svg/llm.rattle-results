# perf-topk — fused partial top-k selection (s154, 2026-12-27)

Machine/threads: **VM (AMD EPYC 9D25), single thread `taskset -c 0`
[VM t1]**, gcc 13.3 `-O3 -march=native`. Sibling benches were running
(loadavg ~5–8), so absolutes are inflated; variants are paired and
order-rotated within each of 15 rounds, and the paired ratios /
medians reproduced across `run1.txt`/`run2.txt`. Never compare these
absolutes to another machine.

Run: `bash build.sh && taskset -c 0 ./topk_bench`

## Engine sampler today (engine-v17)

- Greedy, no debug: `argmax_masked_simd` — already a fused scan.
  profile2 decode `sample` = 0.12% / 0.040 ms of the 33.333 ms
  normed step [VM t1]. **Top-k work gains greedy nothing.**
- `temp > 0`: `sample_token` collects *every* generatable candidate
  (~151.6k of vocab 151936) into `cand_id`/`cand_val`, merge-sorts
  all of them (`sort_cand_desc`, plus two aux Vec allocations per
  call), and only then truncates to `top_k`. With `--top-k 20/40`
  that is a full sort to keep 20/40 values — the entire cost this
  bench removes. `temp > 0, top_k = 0` (full softmax) still needs
  all candidates under the current seeded-draw order; untouched.
- Order contract: descending logit, ties by ascending id (stable
  merge sort over ids scanned ascending). Softmax denom and the
  cumulative RNG draw then walk that order, so exact order ⇒
  identical sampled ids for the same seed.

## Bench

`topk_bench.c`: vocab 151936, 151631 generatable (special-tail +
scattered mask; masked logits set to 1e30 so exclusion is checked),
k = 20/40, 8 rotating logit sets per distribution, scratch
preallocated (full-sort is *not* charged allocation, unlike the
engine). Distributions: approx-normal + peaks (realistic), coarse
0.5-quantized levels (heavy exact ties), ascending (adversarial:
nearly every id inserts; real logits are ~random in id order).

Variants, all masked, all emitting the exact contract order:

- `full-sort`: collect candidates, `qsort` all, take k. (C proxy;
  engine's scalar Rattle merge sort + aux allocs is unmeasured and
  unlikely to beat it.)
- `partial-heap`: size-k min-heap, root = worst kept (lowest value,
  highest id on ties); replace only on strictly better; sort k.
- `threshold-select`: sort first k generatable, then one fused scan
  comparing against the current k-th value; strict `>` insert with
  insertion shift (earlier ids keep tie priority). Common case is
  one compare per logit.

Correctness: heap and threshold vs full-sort, exact id + float bits,
3 dists × 8 sets × k∈{20,40}: **bad=0, ALL EXACT** both runs.

## Timing [VM t1], median ms/call, range over 2 runs

| dist | k | full-sort | partial-heap | threshold-select | paired speedup heap / threshold |
|---|---:|---:|---:|---:|---:|
| normal | 20 | 51.9–52.1 | 0.180–0.188 | **0.153–0.167** | 266–287× / **339–389×** |
| normal | 40 | 52.6–54.2 | 0.198–0.201 | **0.153–0.177** | 243–246× / **324–340×** |
| ties | 20 | 34.9–36.1 | 0.169–0.170 | **0.151–0.162** | 199–212× / **215–263×** |
| ties | 40 | 35.3–35.8 | 0.176–0.177 | **0.134–0.154** | 192–199× / **235–289×** |
| ascending | 20 | 7.3–9.5 | 7.5–7.7 | **3.4–3.7** | 1.0–1.1× / 2.1–2.5× |
| ascending | 40 | 6.8–7.1 | 9.9–15.2 | **5.8–8.7** | 0.5–0.7× / 0.9–1.4× |

Threshold-select wins every realistic case; heap pays sift-down on
the (rare) replacements plus root-compare dependency, and collapses
in the adversarial case where every element replaces. Threshold's
worst case is O(N·k) shifts, bounded and still ≥ full-sort here at
k ≤ 40; for much larger k (≥128, unmeasured) dispatch to heap.

## Ceiling vs profile2 decode step

profile2 normed greedy step = 33.333 ms [VM t1], `sample` 0.040 ms.
Temp+top-k today replaces that bucket with collect+full-sort:
at the C proxy's 35–54 ms median [VM t1] (contended absolutes, so
treat as order-of-magnitude), a temp step is ~68–87 ms
(~11–15 tok/s) before any Rattle-sort premium — **the sampler costs
more than the whole greedy decode step**. Threshold-select at
0.13–0.18 ms [VM t1] puts the temp step back at ~33.4 ms
(~29.9 tok/s normed): a **~2.0–2.6× temp-decode speedup** vs the
C-full-sort proxy, restoring greedy-class speed. Greedy itself:
zero gain, keep SIMD argmax. Fusing selection into the logits
matvec epilogue could additionally hide most of the 0.15 ms scan
(~0.4% of step) — second step, not needed for the win.

## Integration sketch (engine, not done here)

1. In `sample_token`, branch `temp > 0 && top_k > 0 &&
   top_k < generatable_count` (precompute the count in
   `build_mask`) to a new `select_topk_masked` reusing
   `cand_id`/`cand_val` as fixed-k buffers: push first k
   generatable, sort those k (`sort_cand_desc` on k, or insertion
   sort to skip aux allocs), cache `thresh = cand_val[k-1]`, scan
   the rest with mask + strict-`>` insertion shift, update thresh.
2. Denom / RNG / cumulative walk unchanged ⇒ same sampled ids per
   seed. Gate: seeded `--temp 0.7 --top-k 20/40` ids identical to
   v17, greedy gen_sha unchanged, tie/masked unit cases.
3. `want_top5`: select `max(k,5)`, sample from first k, top5 =
   first 5 — drops the separate top-5 scan on the temp path.
4. Assumes finite generatable logits (true for real matvec output);
   NaN order is ill-defined in the current merge sort too.
5. Keep full-sort path for `top_k = 0` / `top_k ≥ count`; consider
   heap dispatch only if a large-k mode is ever added.
