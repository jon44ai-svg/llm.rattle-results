# perf-arena — bump-arena consolidation prototype (s201, 2026-12-27)

Step 2 of s156 (`perf-hugepages/`): consolidate the 927 RepStore
sub-allocs into one 2 MiB-aligned bump arena, advise once. This is a
C layout/coverage prototype, not an engine change.

## Layout arithmetic (gen_sizes.py, real GGUF tensor table)

- Full store: 927 allocs, 457,668,608 B. Bump with 64 B alignment:
  **457,668,608 B, pad 0** (every sub-alloc size is a multiple of
  128 B), so consolidation costs no memory.
- THP-coverable: arena **99.9%** of store vs per-alloc whole-2 MiB
  span cap **42.6%** (s156 audit). Coverage is the arena's whole
  point; advise-only (step 1) cannot pass 42.6%.

## Bench (arena_bench.c)

RAM-capped subset: 440 real sub-allocs in decode order, 301,987,840 B
(two variants resident; VM had ~1.1 GB available). Variants: bump
arena `MADV_HUGEPAGE` (+ `MADV_COLLAPSE` attempt) vs same arena
`MADV_NOHUGEPAGE`, then vs fragmented malloc + advise-large-spans
(step 1). Paired same-round stream ratios, AB/BA alternating,
checksum-gated every round, `taskset -c 3` **[VM t1]**.
Run: `sh build.sh && taskset -c 3 ./arena_bench 11`.

**Contention disclosure:** loadavg ~3–5 [VM t1] throughout, sibling
workers; per-round ratios swing 0.75–1.54. Medians below are
**not a speed claim** — they do not reproduce s156's cleaner
0.82–0.87 arena stream ratio and must not be quoted as one.

| run [VM t1] | arena coverage | frag coverage* | huge/nohuge median | arena/frag median |
|---|---:|---:|---:|---:|
| run1 (9 rounds) | 88.2% | ~56.3% | 1.023 | 1.093 |
| run2 (11 rounds) | 100.0% | ~41.7% | 0.863 | 1.020 |

\* per-VMA smaps sum, may double-count shared VMAs; indicative only.
`MADV_COLLAPSE` rc=-1 run1, rc=0 run2 (coverage 88→100% tracks it);
khugepaged collapse is asynchronous and pressure-dependent, so
coverage at first decode is not guaranteed by advise alone.
Checksums identical every round both runs; nohuge control 0 kB
AnonHugePages both runs.

## Verdict / Rattle surface gap

Layout validated: zero pad, 99.9% coverable, collapse to 88–100%
observed on the subset. Speed: unresolved under contention; s156's
paired result stands as the speed evidence, and any adoption still
gates on a quiet-VM paired run + in-engine decode A/B (decode is
compute-bound below stream ceiling, so end-to-end gain < stream
ratio). Blocked on the same upstream surface as s156/s157: Open
Rattle @01736db1 exposes no madvise (`library/mapped` is
`map_pages`/`unmap_pages` only); ask is `advise_pages(ptr, len,
advice)` beside `map_pages`, surfaced as `mapped::advise` — see
`docs/UPSTREAM-ASKS.md` §2. Engine-side shape once it lands: one
`Vec<u8, Mapped>` arena sized `repacked_bytes`, bump-allocate each
sub-Vec as a slice in decode order, advise once before first touch;
converters keep their current write patterns, only allocation
changes.

## s304 quiet stream rerun (2026-12-27 evening) [VM t1]

Two 11-round runs (`run3.txt`, `run4.txt`), loadavg_start
1.29/0.96. Run3 coverage only 10.4% (collapse failed under
memory pressure, avail ~682 MB) — invalid as a hugepage test,
median huge/nohuge 1.003 recorded for honesty. Run4: coverage
**85.4%** arena vs ~27.8% frag, nohuge control 0 kB,
checksums ok.

| run4 [VM t1] | paired median |
|---|---:|
| arena huge/nohuge | **1.003** (rounds 0.798–1.119, most 0.995–1.015) |
| arena/frag | 0.985 |

Verdict: **sequential-stream hugepage benefit is null** at
85% coverage in the quietest arena run yet — does not reproduce
s156's 0.82–0.87 (full 458 MB store, different pattern mix incl.
TLB-stress where s156 saw 0.74–0.81). Decode streams weights
sequentially, so the stream pattern is the relevant one:
hugepages/arena should not be sold on decode speed. Remaining
case is TLB-stress patterns (attention/KV random access) and
layout hygiene (pad 0, 99.9% coverable) — upstream
`advise_pages` ask stays, priority drops below VNNI decode.
In-engine A/B still owed before any adoption claim.
