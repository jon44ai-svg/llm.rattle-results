# perf-madvise — madvise sequential/willneed on the weight arena (s157, 2026-12-27)

Machine: **VM, 4 vCPU, ~1.5-CPU shared quota**. Every number **[VM t1]**,
pinned `taskset -c 3`. **Contention disclosure (severe):** 8 parallel
workers ran during both runs (loadavg 1m 2.9→8.6 [VM t1]); warm stream
absolutes are ~4–5 GB/s [VM t1] vs the 38.10 GB/s [VM t1] DRAM triad
roofline (`perf-roofline/`, sequential), and cold loads took ~7 s
(~0.06 GB/s [VM t1]) — absolutes are quota/IO-throttled noise, do not
quote them. Headline = **same-round paired ratio vs phase base**
(interleaved rounds, rotated order, median), stable across both runs.
Sequential re-run before quoting absolutes; conclusions below are
"no measurable effect", which contention can only weaken, not fake,
at these ratio spreads.

## How engine-v17 actually loads weights (checked, not assumed)

Default `--prefill repack`: **no file mmap, no resident original
arena.** Load streams each tensor with `read_exact_at` (pread) in
row-groups (64 Q4 rows / 32 Q6 rows) and repacks into anonymous
`Vec` allocations; Qwen3-0.6B Q4_K_M: `orig_bytes=390491136`,
`repacked_bytes=457668608`, `arena_bytes=0` (engine-v17/bench.txt,
repack_s≈0.97 s, load_s≈1.21 s in that earlier run). Decode streams
the ~458 MB anonymous repacked store once per token.
`--prefill orig-drop` instead preads the whole 390,753,280 B data
section into a page-aligned `Vec<u8, Mapped>` anonymous arena, keeps
it through first prefill, drops it before decode. So madvise has
three candidate surfaces: (A) the anon repacked store, (B) a
hypothetical file mmap, (C) load-time advice on the GGUF fd/mmap.

## What was built

`madvise_bench.c` — sequential u64 stream (4 accumulators) over the
full arena, decode-like (every weight byte once, in order; pure
stream = bandwidth ceiling, engine decode is compute-bound below
it). Phase A: 457,668,608 B anon arena, advice toggled per round on
the same VMA (NORMAL/SEQUENTIAL/WILLNEED/RANDOM), 15 rounds; A2:
fresh arena, `MADV_HUGEPAGE` before first touch (THP mode here is
`madvise`), 15 rounds + smaps_rollup. Phase B: file mmap of the
396,705,472 B GGUF, warm page cache, advice toggled, 15 rounds.
Phase C: cold load+first-stream, page cache evicted
(`posix_fadvise DONTNEED`) before every sample, 5 rounds: pread
(engine now) ± fadvise SEQUENTIAL/WILLNEED, mmap+touch ± madvise
SEQUENTIAL/WILLNEED, mmap `MAP_POPULATE`. Checksum identical across
every variant/round, both runs (`ALL CHECKSUMS MATCH`,
file_sum=d314ee788da2a739).

Run: `bash build.sh && taskset -c 3 ./madvise_bench [model.gguf]`
(default model path is this VM's; ~5 min under contention, mostly
phase C).

## Results [VM t1], paired ratio vs phase base (run1 / run2)

| phase [VM t1] | SEQUENTIAL | WILLNEED | RANDOM/other |
|---|---:|---:|---:|
| A anon warm (vs NORMAL) | ×1.003 / ×1.017 | ×0.940 / ×1.005 | RANDOM ×0.922 / ×1.002 |
| B file-mmap warm (vs NORMAL) | ×1.030 / ×1.001 | ×0.999 / ×1.001 | RANDOM ×0.971 / ×1.001 |
| C cold pread (vs plain pread) | fadvise SEQ ×0.987 / ×0.978 | fadvise WILLNEED ×0.967 / ×0.971 | mmap NORMAL ×0.949 / ×0.949, mmap SEQ ×0.958 / ×0.980, mmap WILLNEED ×0.979 / ×0.972, POPULATE ×0.966 / ×0.964 |

A2 HUGEPAGE: advice accepted, AnonHugePages 327,680 kB (run1) /
446,464 kB (run2) of 448,696 kB RSS — THP collapse really happens —
but the phase is unpaired (runs after A), so its stream median
(203 ms run1 / 88 ms run2 [VM t1]) cannot be ratioed against A
honestly under this contention. No evidence of harm; benefit
unproven here. A paired two-arena HUGEPAGE test needs ~916 MB and a
quiet VM.

## Recommendation

**Do not add madvise SEQUENTIAL/WILLNEED anywhere.** Warm anon and
warm file-mmap paired ratios are ×1.00±0.03 [VM t1] (run-to-run
spread exceeds any signal; even RANDOM is ×1.002 in run2, the
control that proves the null). This matches the mechanism: the
repacked store is anonymous and fully faulted at load, so there is
no readahead left to hint; SEQUENTIAL/WILLNEED only matter for
file-backed fault-in. Cold load: plain pread (current engine) is
the best variant in both runs; every advice/mmap variant is
×0.95–0.99 [VM t1], i.e. no load-time win either (caveat: cold =
guest page-cache-cold only; overlay/host cache may still serve, and
IO was throttled — retest on a quiet VM / real disk before treating
the small cold deficit as real; the null for advice is the robust
part). The one live candidate is `MADV_HUGEPAGE` on the repacked
store (TLB reach over 458 MB streamed per token; collapse verified)
— worth a paired quiet-VM test, not a blind merge.

## Integration sketch (if HUGEPAGE or fadvise is ever adopted)

Checked in Open Rattle @01736db1 (`~/workspace/openrattle-01736db1`):
**no madvise surface exists** — `library/os` is lock/semaphore/
thread_local/intrinsics only, and `std::os::linux` has zero madvise
hits (the runtime uses SYS_MADVISE/MADV_DONTNEED internally for page
discard, `compiler/backend/runtime/src/pages.rt`, not exposed).
`library/mapped` (`Mapped` allocator) is `map_pages`/`unmap_pages`
intrinsics only, no advice hook. What *does* exist:
`std::os::linux::fadvise64(fd, off, len, advice)` and `readahead`,
with the raw fd reachable via `std::os::unix::AsRawFd` — so the
load-time fadvise variant is a 3-line engine change (advice
constants: POSIX_FADV_SEQUENTIAL=2, WILLNEED=3), but per phase C it
buys nothing. HUGEPAGE would need a new core intrinsic
(`advise_pages(ptr, len, advice)` beside `map_pages` in
`library/core/src/operations.rt`) plus a `Mapped`-allocator or
RepStore hook applied before first touch of each large Vec — an
upstream/compiler change, gated on the paired quiet-VM result.
