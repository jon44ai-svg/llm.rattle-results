# perf-hugepages — MADV_HUGEPAGE on the repacked weight store (s156, 2026-12-27)

Machine: **VM, 4 vCPU, ~1.5-CPU shared quota**, THP mode `madvise`,
2 MiB hugepages. Every number **[VM t1]**, pinned `taskset -c 3`.
**Contention disclosure:** parallel workers throughout (loadavg 1m
5.5 run1 / 8.4 run2 [VM t1], ~0.95 GB MemAvailable); absolutes are
throttled (stream ~3–5 GB/s [VM t1] vs 38.10 GB/s [VM t1] roofline
triad) — do not quote them. Headline = **same-round paired ratio
huge/base** (11 rounds, AB/BA alternating, median), two runs.
Follow-up to s157 (`perf-madvise/`): collapse verified there, benefit
unproven because unpaired; this is the paired test.

## Alignment audit (audit.py, GGUF tensor table + engine-v17 layouts)

RepStore is **not one arena**: 168 Q4 + 29 Q6 tensors × sub-Vecs
(`u/scales/mins/d/dmin`, `c/scales/d`) = **927 separate allocations**,
457,668,608 B total (matches `repacked_bytes`). Sizes: 714 allocs
<128 KiB (heap-resident, never THP), 213 ≥128 KiB holding 91.8% of
bytes, only **17 ≥2 MiB holding 46.3%** (the 151936×1024 token_embd
Q6 `c` alone is 148.4 MiB). Even perfectly 2 MiB-aligned and advised,
per-alloc whole-2MiB spans cap THP coverage at **42.6% of the store**.
Sub-alloc sizes are all multiples of 128 B; nothing guarantees
2 MiB (or even page) alignment for the small meta arrays — irrelevant,
they are cache-resident-ish, the `u`/`c` streams are the TLB load.

## What was built

`hugepages_bench.c` — Phase 1: two 457,668,608 B anonymous arenas,
`MADV_NOHUGEPAGE` vs `MADV_HUGEPAGE` before first touch, identical
fill; patterns: sequential stream (decode-like), 64 KiB chunks
shuffled, one 64 B line per 4 KiB page shuffled ×16 (TLB stress).
Phase 2: fragmented RepStore replica (exact 927 sub-alloc sizes via
malloc, huge variant advises every alloc with a ≥2 MiB page-aligned
span), stream fwd/rev. AnonHugePages attributed per-VMA from
`/proc/self/smaps`; checksums identical everywhere, both runs.
Run: `bash build.sh && taskset -c 3 ./hugepages_bench 11` (~40 s
under contention; needs ~916 MB).

## Results [VM t1], paired huge/base median (run1 / run2; <1 = huge faster)

| pattern [VM t1] | ratio run1 | ratio run2 |
|---|---:|---:|
| arena stream | 0.822 | 0.869 |
| arena 64 KiB-chunk-shuffled | 0.746 | 0.789 |
| arena 64 B/page-shuffled ×16 | 0.739 | 0.805 |
| fragmented stream fwd | 0.812 | 0.913 |
| fragmented stream rev | 0.947 | 0.906 |

AnonHugePages: base 0 kB always; single arena 409,600 / 446,464 kB
of 446,942 kB (**92–99.9%**); fragmented advised **172,032 kB =
38.5%** both runs (near the 42.6% audit cap; malloc mmap alignment
wastes the rest). Per-round ratio spreads are wide under contention
(e.g. arena stream 0.65–1.21 [VM t1] run2) but every median in both
runs is <1, and the TLB-stress pattern shows the largest effect, as
the mechanism predicts. Caveat: pure-stream ratios overstate engine
gain — decode matvec is compute-bound below stream ceiling
(s118/s157), so expect a smaller end-to-end effect; still, fragmented
advise alone (no layout change) measured 0.81–0.95 [VM t1] here.

## Recommendation / upstream ask

Worth adopting, in two steps. (1) **Advise-only**: `MADV_HUGEPAGE`
on each large repacked sub-alloc before first touch — 38.5% coverage,
measured win above, zero layout change. (2) **Consolidate** RepStore
sub-allocs into one 2 MiB-aligned bump arena (decode order) and
advise once — 92–99.9% coverage, stream ratio 0.82–0.87 [VM t1];
bigger change, do after (1) is measured in-engine. Both need the
upstream surface s157 found missing in Open Rattle @01736db1: no
madvise exposed (`library/mapped` is `map_pages`/`unmap_pages` only).
**Ask: core intrinsic `advise_pages(ptr, len, advice)` beside
`map_pages` in `library/core/src/operations.rt`, surfaced as e.g.
`mapped::advise(&mut [u8], Advice::HugePage)`** (constants
MADV_HUGEPAGE=14, MADV_NOHUGEPAGE=15), applied in `convert_q4_nib64`/
`convert_q6` right after each `vec![...]` alloc (or via a
`Vec<T, Mapped>` + advise hook). Until then this stays a C-side
result; re-run paired on a quiet VM / 3450U before quoting absolutes,
and gate any merge on an in-engine decode A/B, not this stream ratio.
