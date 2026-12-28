# bench-s484-origdrop-load — s484 orig-drop load overlap probe [VM]

Row s484: "Kernel orig-drop load overlap probe". Disjoint probe
only: no engine edit, no promotion. Question: in `--prefill
orig-drop`, how much of load is serial phases that could overlap
(arena zero+read, then serial repack), and does `--load-threads`
help there at all?

Code facts (engine-v19-kvauto/engine.rt, shipped source):
- orig-drop: `arena.resize(data_len,0)` (zero ~391 MB) then one
  serial `read_exact_at` of the whole data section, THEN serial
  `repack_one` per tensor. `load_threads` is never consulted on
  this path. Arena kept through first prefill, dropped before
  decode (`arena_vec = None`, untimed).
- repack: `repack_stream` fuses pread+repack per row-group over
  up to `load_threads` threads (read/repack already overlapped).
- Timing lines: `repack_s` starts AFTER the arena read in
  orig-drop (so load_s - repack_s ~= header+tokenizer+zero+read),
  but INCLUDES streaming reads in repack mode. `load_s` is the
  comparable total.

## Method (planned)

Existing binary `/tmp/s458/engine_v19kvauto` (sha256 6a36ba28...,
870,416 B, same as s452/s458; source = shipped engine-v19-kvauto,
not rebuilt). Model Qwen3-0.6B Q4_K_M `~/workspace/models/`,
pp128 ids, gen16 (load is the subject; identity via gen_sha
equality across arms), default `--kv f32`, NO taskset (load
threads need cores; label [VM load tN], never compare absolutes
to [VM t1] benches). 4 rounds x 4 arms, order rotated per round:

- A = `--prefill orig-drop --chunk 64 --load-threads 1`
- B = `--prefill orig-drop --chunk 64 --load-threads 4`
- C = `--prefill repack --chunk 128 --load-threads 1`
- D = `--prefill repack --chunk 128 --load-threads 4`

Plus `micro.c`: arena-phase microprobe on the same 391 MB data
section (pagecache-warm): (1) fresh mmap + memset 0 + pread
(current orig-drop sequence), (2) fresh mmap + pread only,
(3) fresh mmap + pread in 4 disjoint chunks/threads,
(4) munmap of a fully-touched 391 MB arena (the drop cost).
5 reps each, median. Overlap ceiling arithmetic from medians.

Contention: overnight wave running (loadavg 1m 2.70 at planning).
Paired per-round ratios are headline; absolutes labelled
steal-affected, not quotable as quiet truth.

## Hypotheses

Written and committed before any s484 run [VM load]:

- H1 identity: all 16 runs rc=0, fallback=0, one gen_sha across
  arms. Why: modes/threads change residence/scheduling only.
- H2 orig-drop ignores load-threads: paired B/A load_s median
  0.90-1.10. Why: orig-drop path never reads load_threads;
  repack_one is serial. If B/A << 0.9, something else (pagecache
  order effects) is confounding.
- H3 repack parallel fill pays: paired D/C load_s median <= 0.75
  despite contention. Why: fill_q4/q6_groups fuse pread+repack
  over 4 threads; s202 parload was built for this. If >= 0.90,
  contention/pagecache serializes it on this VM and thread
  overlap claims need a quiet rerun.
- H4 orig-drop load penalty vs best repack: paired A/D load_s
  median >= 1.30. Why: A = zero+serial read+serial repack;
  D = parallel fused read+repack, no arena. This is the prize
  for overlapping/parallelizing orig-drop load.
- H5 arena phase share: (load_s - repack_s)/load_s for arm A
  median 0.15-0.45. Why: 391 MB zero+pread from pagecache is
  ~0.1-0.4 s quiet vs serial repack of ~360 MB orig bytes;
  under contention both inflate. If < 0.10, overlapping the
  read buys little and parallel repack is the whole game; if
  > 0.45, read/zero overlap is first-order.
- H6 micro zeroing cost: (zero+pread) / (pread-only) median
  >= 1.10, and parallel-pread4 / serial-pread-only <= 0.75
  [VM load, pagecache]. Why: memset 391 MB + page faults then
  overwrite is pure waste vs faults-on-write; 4 disjoint preads
  parallelize fault+copy. If zeroing ratio ~1.0, resize(0) is
  already lazy/cheap in the Mapped allocator and that lever dies.
- H7 drop cost negligible: munmap 391 MB touched arena median
  <= 5% of arm A load_s median. Why: munmap is page-table
  teardown, no copy. If large, overlapping drop with decode
  (background thread) enters the queue.
- H8 RSS sanity: peak VmHWM A/B exceeds C/D by 330-390k KiB.
  Why: s452/s458 diff 359.5k KiB, load-invariant.

## Hypotheses checked

Run 2026-12-28 ~02:05-02:08 IST, hypotheses commit `fbef1d4`,
binary sha256 `6a36ba28...` (unchanged), arena_bytes
390,753,280. Contention throughout: loadavg 1m 0.87-6.72
(overnight wave; micro reps quantize to ~0.1 s steal ticks).
Paired ratios headline; absolutes steal-affected [VM load tN].

Engine medians load_s / repack_s: A orig t1 2.736/1.692,
B orig t4 2.458/1.476, C rep t1 2.826/2.318, D rep t4
2.036/1.675. Paired load_s: B/A 0.9298 (1.0575/0.9718/0.5723/
0.8878), D/C 0.6996 (0.9762/0.5784/0.7511/0.6480), A/D 1.5758
(1.096/1.6498/1.6961/1.5018), A/C 1.0215. Arena-phase share
(load-repack)/load, arm A median 0.344 (~0.94 s).

Micro (2 runs, medians): zero+pread 0.760/0.900 s, pread-only
0.354/0.300 s, pread-x4 0.201/0.259 s, munmap-touched
0.082/0.086 s.

| # | predicted | measured [VM load] | verdict | changes |
|---|---|---|---|---|
| H1 | one gen_sha, fallback=0, rc=0 | gen_sha `a029403d25f2` 16/16 (gen16), fallback=0 | held | identity gate passes |
| H2 | B/A load_s 0.90-1.10 (flag ignored) | paired median 0.9298, rounds 0.57-1.06 | held (median) | confirms code read: `--load-threads` is a no-op for orig-drop load; spread = contention, r3 A was steal-hit (load 3.884) |
| H3 | D/C load_s <= 0.75 | 0.6996, rounds 0.58-0.98 | held | parallel fused read+repack pays ~30% load even contended; the overlap orig-drop lacks |
| H4 | A/D load_s >= 1.30 | 1.5758, rounds 1.10-1.70 | held | orig-drop load is ~58% slower than best repack load paired; prize quantified |
| H5 | arena share A 0.15-0.45 | 0.344 (~0.94 s of 2.736) | held | read/zero phase is first-order, not a rounding error |
| H6 | zero+pread/pread-only >= 1.10; pread-x4/serial <= 0.75 | 2.15x and 3.00x (two runs); x4 ratio 0.57/0.86 | zeroing held strongly; x4 mixed | `resize(data_len,0)` zeroing is the single biggest load waste: ~0.41-0.60 s, 15-22% of arm A load_s, for bytes immediately overwritten. Parallel pread helps run1, contention-masked run2 |
| H7 | munmap <= 5% of A load_s | 0.082-0.086 s = 3.0-3.1% | held | drop-overlap not worth a thread for load; note it is still ~2.5 decode steps (~33 ms) of stall between prefill and decode |
| H8 | HWM orig-repack diff 330-390k KiB | 872,774 vs 495,314/495,198 KiB, diff ~377.5k | held | (repack HWM lower than s458's 513k: gen16 vs gen128 KV/logits footprint) |

## Overlap ceiling + recommendation

Serial orig-drop load today [VM load, contended medians]:
header/tokenizer + zero+read ~0.94 s, then serial repack
1.69 s = 2.74 s. Levers, in order:
1. **Kill the zeroing** (uninit arena / set_len-style): micro
   says arena phase 0.76-0.90 -> 0.30-0.35 s, saving
   ~0.41-0.60 s (~15-22% of load) with zero overlap machinery.
   Needs a safe uninit path in the Mapped allocator — check
   what Vec::with_capacity_in + resize compiles to first.
2. **Parallelize orig-drop repack** like repack_stream
   (group-parallel fill from arena slices instead of preads):
   D/C = 0.70 on whole load suggests repack phase
   1.69 -> ~1.2 s. Also makes `--load-threads` honest in
   orig-drop mode.
3. **Overlap read with repack** (chunked pread, repack tensors
   as their bytes land) or parallel pread-x4 (0.20-0.26 s):
   only worth it after 1+2; ceiling then is header +
   max(read, repack) ~= 1.3-1.5 s load, ~45% below today and
   below repack-t4's 2.04 s, while keeping orig-layout
   prefill. All figures contention-inflated; re-gate quiet.
4. Drop overlap: skip (H7).

Next row candidate: orig-drop load v2 = uninit arena +
group-parallel repack-from-arena, gate gen_sha identity +
paired load_s vs A and D, hypotheses first. No engine change
made here (probe only, disjoint).

Files: run.py, run.log, results.json, run_r*.txt (raw),
micro.c, micro.log.
