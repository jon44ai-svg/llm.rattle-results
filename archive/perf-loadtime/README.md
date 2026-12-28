# perf-loadtime — parallel pread of tensor sections at load (s158, 2026-12-27)

Machine: **VM, 4 vCPU, ~1.5-CPU shared quota**. Serial **[VM t1]**
(cpu3), 2-thread **[VM t2]** (cpus 3,1 = distinct L2 pairs), 4-thread
**[VM t4]** (cpus 3,1,2,0). **Contention disclosure (severe):**
loadavg 1m 5.5–7.4 during both runs (many parallel workers). Warm
absolutes (0.9–3.4 GB/s) are far below the 38.10 GB/s [VM t1] DRAM
triad roofline — quote only the **same-round paired ratio vs serial**
(interleaved rounds, rotated order, median), which agreed in
direction and rough magnitude across both runs. Cold absolutes are
IO-throttle-bound (below). Sequential quiet re-run before quoting
absolutes.

## How engine-v17 loads (checked)

Default `--prefill repack`: fully serial. `repack_stream` preads each
tensor with `read_exact_at` in row-groups (64 Q4 rows / 32 Q6 rows,
tens of KiB) and scalar-repacks it, one tensor at a time
(wout/embedding first, then 28 layers × 7 tensors). Earlier run:
`orig_bytes=390491136 repacked_bytes=457668608 repack_s≈0.97
load_s≈1.21` (engine-v17/bench.txt). `--prefill orig-drop` preads the
whole 390,753,280 B data section in one serial `read_exact_at`, then
repacks serially from RAM. Either way load is single-threaded
pread+repack, so both halves are parallelisable by section.

## What was built

`loadtime_bench.c` — data section (offset 5,952,192, len
390,753,280 B of the hash-verified Qwen3-0.6B Q4_K_M GGUF) split
into T contiguous 64 KiB-aligned sections; each thread preads its
section in 64 KiB chunks (engine row-group scale) into its slice of
one arena. Modes: pread-only, and pread+repack-sim (in-place
nibble-swap transform per chunk immediately after its pread — a few
ops/byte + write-back; a floor for real repack CPU, which also
expands 390→458 MB). Phases: warm page cache (5 rounds), cold
(`posix_fadvise DONTNEED` evict before every sample, 3 rounds;
guest-cache-cold only). Thread spawn included in timing. Checksum
(FNV-1a over arena, untimed) identical across thread counts, modes
separately, both runs: raw `e62942d4da4c94e8`, sim
`f630a9d367b84121`, `ALL CHECKSUMS MATCH`.

Run: `bash build.sh && ./loadtime_bench [model.gguf]` (~2.5 min,
mostly cold phase).

## Results, paired ratio vs serial same mode+phase (run1 / run2)

| phase | mode | serial median | ×t2 [VM t2] | ×t4 [VM t4] |
|---|---|---:|---:|---:|
| warm | pread-only | 0.361 / 0.422 s [VM t1] | ×1.46 / ×2.02 | ×2.46 / ×3.34 |
| warm | pread+sim | 0.469 / 0.405 s [VM t1] | ×1.54 / ×1.32 | ×2.71 / ×3.15 |
| cold | pread-only | 7.22 / 7.29 s [VM t1] | ×0.99 / ×1.02 | ×0.99 / ×1.01 |
| cold | pread+sim | 7.38 / 7.20 s [VM t1] | ×1.02 / ×1.00 | ×1.02 / ×1.00 |

Warm: parallel pread+transform scales ×1.3–1.5 at t2 and ×2.7–3.2
at t4 despite quota+contention — the work is CPU/copy-bound once
cached, and threads help almost linearly in quota terms. (t4 > t2
by ~2× even though quota is ~1.5 CPU: contended neighbours, not a
clean scaling law; direction is the claim.)

Cold: **flat ~7.2–7.3 s at every thread count** (~54 MB/s) — a hard
IO throttle/token-bucket on this VM's storage path, identical to
s157's cold loads. Parallel pread buys exactly nothing cold here;
the bottleneck is bytes/sec delivered, not queue depth or CPU.
This says nothing about real NVMe, where cold parallel pread
usually helps via queue depth — unproven, needs Jon's 3450U or a
quiet disk. First cold sample of each run was faster (3.17 / 2.76 s
[VM t1], partial host cache) and is excluded by the median.

## Ceiling / amortisation

Warm serial load_s≈1.21 s [VM t1] (bench.txt; repack 0.97 of it).
At the warm sim ratios, t4 parallel load → ~0.4–0.5 s, saving
**~0.7 s per process start**; t2 → ~0.8 s, saving ~0.4 s. Absolute
ceiling (zero load) is the full 1.21 s warm / ~7.3 s cold-on-this-VM,
and cold parallel saves ~0 of the cold part here.
Amortised saving of ~0.7 s: at decode 28.45 tok/s [VM t1] that is
~20 tokens' worth of wall time; per generated token it is
5.5 ms/token over a 128-token run (~16% of decode wall),
0.68 ms/token over 1024 tokens (~2%), 0.09 ms/token over 8192
(~0.25%). So this matters for one-shot CLI / short-gen UX and
bench turnaround, and is noise for long generation. It does not
move the north-star tok/s ratios.

## Rattle threading availability (checked @01736db1)

Available: `std::thread::scope` (scoped threads may borrow;
`library/std/src/thread/scoped.rt`), `thread::spawn`/`Builder`,
`available_parallelism`, `Arc`/`Mutex`/`Barrier`/atomics
(perf-threads/README.md). engine-threaded already runs a spawn-based
worker pool, so the surface is proven in-tree. Unverified: whether
`&File` is `Sync` for shared `read_exact_at` across scoped threads —
pread itself is thread-safe at the OS level, and the fallback is
trivial (open the GGUF once per thread).

## Recommendation

**Worth doing, low priority, warm-path only.** Parallelise
`repack_stream` by work unit, not by tensor: token_embd/output is
~128 MB of the 390 MB (Q6_K 151936×1024), so tensor-granular
partitioning caps speedup at ~×3 and imbalances; split large
tensors by row-group ranges and assign units byte-balanced across
`min(available_parallelism, 4)` scoped threads. Each thread builds
its own RepStore fragment; main thread concatenates fragments in
deterministic tensor order and remaps `rep_idx` (bit-identical
store, same checksums/gen_sha gate). Expected ~0.7 s saved per
warm start [VM t4] (×2.7–3.2 on the load phase), ~0 cold on this
VM's throttled storage. Do it when CLI startup/short-run UX is the
target; kernel work (decode/prefill ratios) outranks it. Re-bench
cold on real disk before claiming any cold win.
