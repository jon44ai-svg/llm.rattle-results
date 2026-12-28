# perf-lean52 — s415 glance prune, s418 prefix KV reuse, s421 attn ctx1k/4k

Standalone C spikes [VM t1], `taskset -c 1`, paired rounds, medians.
Nothing integrated; engine is `engine-v19-kvauto` (shipped).

## Hypotheses (written before runs, rule 12)

- H1 (s415): 1-bit sign sketch + exact Cauchy bound
  (|dot-est| <= ||h||*|| |w|-mean|w| ||, est = mean|w|*sum(sign(w)*h))
  on vocab 151936 x H1024 int8 weights, 32 queries: survivors
  <=5% of vocab and glance/dense paired time <=0.95 [VM t1],
  argmax identical to dense on every query. Why: bound should
  prune the long tail; sketch is sign-flip adds only. Gate from
  row: paired decode >=1.05 — head is ~23% of decode, so head
  time must fall >=~19% (ratio <=0.81) to clear it alone.
  Caveat: synthetic weights/queries, not QA+ppl corpus; a pass
  here only earns a real-corpus gate, a fail closes it cheaply.
- H2 (s418): exact prefix KV reuse, prefix 512 + suffix 32
  tokens, KV f32 229376 B/token: hash-lookup + memcpy reuse of
  prefix KV is >=2x faster than recomputing prefix prefill
  [VM t1], reused bytes memcmp-identical. Recompute priced at
  measured engine prefill tok/s (pp128, same session) — modelled
  denominator, labelled as such; copy/lookup measured directly.
  Identical ids follow if suffix compute is deterministic on
  identical KV (engine greedy is); no engine change in spike.
- H3 (s421): decode attention pair_fused shape (nq16 nkv8 d128,
  group2, per layer) at ctx1024/4096: 2-row-interleaved K/V
  loops + software prefetch, per-row arithmetic order unchanged,
  is bit-identical (memcmp) and paired >=1.15 at ctx1024
  [VM t1]. Why: ILP across independent rows + hides KV latency;
  ctx4k KV (8*4096*128*4*2 = 32MiB/layer) exceeds L3, so gain
  should grow or hold at 4k if latency-bound, shrink if BW-bound.

## Hypotheses checked (run1-3.txt; loadavg 0.7-3.1, sibling-contended,
paired ratios only [VM t1])

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 s415 | survivors <=5%, glance/dense <=0.95, argmax exact | survivors 1.0/151936 (0.00%), argmax 32/32, but glance/dense 1.05/1.10/1.11 | **failed on cost**: bound prunes everything (synthetic queries row-aligned, margin unrealistic — real corpus survivors will be higher), yet sign-sketch pass costs ~dense. No decode gain; needs bit-packed sketch (popcount tiers) cheaper than dense Q6 before any corpus gate. Dense here is int8->f32 convert, not engine Q6 kernel — ratio indicative only |
| H2 s418 | reuse >=2x wall, memcmp identical | copy+hash 0.024-0.073s (1.6-5.0 GB/s, contention), memcmp identical, modelled wall 512+32 = 14.8-16.2x at pp64.39 tok/s bench-fair5 denominator | **held, modelled**: even at 1.6 GB/s copy is ~100x cheaper than prefix recompute; gate >=2x clears with huge margin for any prefix >> suffix. Not integrated: engine needs KV block store keyed by token-id hash + suffix-only prefill path; identical ids by determinism on identical KV, to verify in-engine |
| H3 s421 | prefetch+interleave >=1.15 ctx1024, bit-identical | bit-identical memcmp both ctx; vs pair_fused-shaped baseline (register V acc, shared K/V) prefetch-only paired 0.916x ctx1024, 0.992x ctx4096 (run3, quietest) | **failed/null**: HW prefetcher already tracks KV stream (cf s130). Earlier 1.39-1.56x (run1/2) was vs per-head / load-store-V baselines the engine does not have — not a claim. Attention at ctx4k is BW/latency saturated; next lever is KV bytes (f16 already opt-in) or layout, not prefetch |

What it changes: s415 closed in sign-sketch form; s418 is the
biggest modelled win here and earns an in-engine exact-reuse
implementation row; s421 prefetch closed, pair_fused stands.
