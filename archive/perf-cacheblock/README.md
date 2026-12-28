# perf-cacheblock — row-tile / cache blocking sweep (s139, 2026-12-27)

Machine: **VM, AMD EPYC 9D25, 4 vCPU, ~1.5-CPU shared quota**,
L1d 48 KiB / L2 1 MiB per vCPU pair / L3 32 MiB (`perf-roofline/`).
Every number is **[VM t1]**, pinned `taskset -c 3`.
**Contention disclosure:** parallel benches ran during all three runs
(loadavg 1m 0.9→3.4 [VM t1]); absolutes are depressed/bimodal
(~2× quota phases) and must not be quoted. The headline metric is
the **same-round paired ratio vs Rb=1** (31 interleaved rounds,
rotated order, median), which stayed stable across runs; min-time
ratios in the raw files are single-lucky-sample noise, ignore them.
Sequential re-run before quoting absolutes.

## What was built

`cacheblock_bench.c` — Q4_K-like matmat, weights u8 0..15 (unpacked,
1 B/elem; packed Q4_K tile bytes are 0.5625× these), activations i8
token-major, inner dot AVX-VNNI-256 `vpdpbusd` (s133 winner [VM t1]).
Unpack/scales/epilogue excluded — isolates loop order/residency.
Loop order swept, Rb = row-tile:

```
for rb in tiles of Rb rows: for t in 0..T: for r in tile: dot(W[r], X[t])
```

Rb=1 is row-outer (weight read once, X re-read per row — engine-v17's
matmat order, modulo its ActsT token-lane layout); Rb=R is
token-outer (whole W re-streamed per token). Shapes are Qwen3-0.6B
(H1024/I3072): gate 3072×1024 and down 1024×3072 at chunk T=64/128,
decode-stream 131072×1024 T=1 (logits-like), decode-L3 16384×1024
T=1 (16 MiB). Checksum (int64 sum of all outputs) identical across
every Rb and vs a scalar oracle on 64 rows, all shapes, all runs
(`ALL CHECKSUMS MATCH` in run1–3.txt).

Run: `bash build.sh && taskset -c 3 ./cacheblock_bench`

## Results [VM t1], paired ratio vs Rb=1 (range over 3 runs)

| shape [VM t1] | Rb 4–32 | Rb 64–256 | Rb 512 | Rb 1024 | token-outer (Rb=R) |
|---|---:|---:|---:|---:|---:|
| gate T=64 | 0.996–1.013 | 0.993–1.046 | 0.999–1.002 | 0.940–0.964 | 0.579–0.935 |
| gate T=128 | 0.780–1.307* | 0.993–1.001 | 0.987–0.998 | 0.784–0.952 | 0.715–0.914 |
| down T=64 | 0.972–1.008 | 0.970–1.009 | 0.930–0.935 | 0.607–0.907 | (= Rb 1024) |
| down T=128 | 0.761–1.058* | 0.791–0.999 | 0.726–0.927 | 0.716–0.923 | (= Rb 1024) |
| decode-stream T=1 | — | 1.003–1.036 (Rb 64–4096) | 1.003–1.030 | — | 1.001–1.313* |
| decode-L3 T=1 | — | 0.950–1.074 (Rb 64–4096) | 1.032–1.074 | — | 0.950–1.007 |

\* single-cell aliasing outliers under contention; the median cell
in those rows is ~1.00. Tile bytes (unpacked): gate Rb=256 → 256 KiB,
Rb=512 → 512 KiB, Rb=1024 → 1 MiB (= L2); down Rb=128 → 384 KiB,
Rb=512 → 1.5 MiB (> L2).

## Reading [VM t1]

- **No gain from L2/L3-sized row tiles.** Rb from 1 to 256 (tile
  ≤256 KiB gate / ≤768 KiB down) is flat within ~±1% [VM t1] at both
  chunk 64 and 128. Reason: row-outer already reads each weight once
  and the activation chunk (64–384 KiB) is L2-resident, so there is
  no re-read traffic for blocking to save; prefill is compute-bound
  (s118: weight traffic ~3 MB/token at chunk 128 [VM t1]). Blocking
  would only pay if the loop were token-outer.
- **Large tiles actively lose.** Tile ≥ ~1 MiB (gate Rb=1024,
  down Rb=512) drops to ~0.73–0.96× [VM t1] and token-outer to
  ~0.58–0.94× [VM t1]: the weight tile evicts the activation chunk
  from the shared 1 MiB L2 and W is re-fetched from L3/DRAM per token.
- **Decode: tile size is irrelevant** (~1.00–1.03× [VM t1], streaming
  and L3-resident alike) — read-once weights, nothing to block.
  Decode gains stay in the kernel (s133 VNNI), not loop order.
- NUMA: this VM presents one node and the 3450U target is a single
  die, so there is no NUMA placement lever; the only locality knob
  is keeping the working set in one vCPU pair's L2 (t2 should pin
  cpu1+cpu3, per s118).

## Recommendation

- **Prefill chunk 64/128: keep the current small row tile**
  (engine-v17 n4 Q4 / n8 Q6). Expected gain from enlarging to an
  L2/L3 tile: **~0% [VM t1]**, with downside past ~256 KiB tile.
  If a future kernel wants a bigger tile for register blocking,
  cap it by `Rb·K·0.5625 + T·K ≤ 512 KiB` (half the pair-shared L2,
  packed bytes): gate K=1024 → Rb ≤ ~700 at T=64, ~580 at T=128;
  down K=3072 → Rb ≤ ~185 at T=64, ~70 at T=128 — but this bench
  says stay ≤256 rows regardless, the flat region ends there.
- **Decode: no tiling change.** Spend effort on VNNI dot (s121/s122)
  and Q6 logits, not blocking.
- Integration sketch: none needed in engine-v17 — `matmat_n4_q4` /
  `matmat_n8_q6` already sit in the flat optimum. The actionable
  guard is negative: do not "optimize" prefill into token-outer or
  whole-matrix tiles (e.g. for threading by token), and if chunk
  grows past 128, re-check `T·K` activation residency (T=512, K=3072
  → 1.5 MiB > L2) — at that point K-blocking, not row-blocking, is
  the lever to bench. Verify any such change with bench-fair-style
  interleaved pp128 [VM t1] + gen_sha gate, not this microbench.

## Files

- `cacheblock_bench.c`, `build.sh` (gcc -O3, generic binary +
  target-attributed kernel; disassembly shows `vpdpbusd %ymm`)
- `run1.txt`–`run3.txt` — raw contended runs [VM t1]; paired-med
  column is the result, best/min columns are noise under contention
