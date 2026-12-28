# perf-q6-roofline-s480 — Q6_K bandwidth roofline (s480)

Row s480: "Kernel Q6_K bandwidth roofline". Disjoint dir only; no
shipped-engine edit, no promotion, no downloads, no VNNI, no
.kanban/STATUS edits (parent syncs board).

Question: is the shipped Q6 decode kernel (r32-i8-2acci, 276 B/block
repacked vs 210 B/block orig Q6_K, hoist+u16 form = s469 variant E,
the best exact form there) bound by memory bandwidth or by per-byte
kernel work? Prior evidence is indirect: perf-roofline STREAM triad
38.10 GB/s DRAM [VM t1] vs Q6 token stream ~15.5-17 GB/s orig
(perf-decode-q6 paired) and ffn_down cache-ish 21.70-21.87 GB/s orig;
slim layouts (212/244 B) lost badly (perf-decode-q6, perf-slimq6).
Missing: the actual Rattle kernel's GB/s as a function of working-set
residency (L2/L3/DRAM), against a pure-read ceiling at the same
footprints in the same session. If kernel GB/s barely rises when the
weights fit in cache, bandwidth is not the binding constraint and
bytes/block reductions cannot pay; ops/elem is the lever.

Method: Rattle probe (`gen_probe.py` -> `probe.rt`, unproved -O3,
taskset [VM t1]), cols=1024 (blocks=4) fixed, rows sweep
512 / 1024 / 4096 / 16384 / 151936 => repacked footprint
0.57 / 1.13 / 4.52 / 18.1 / 167.7 MB (1104 B/row repacked,
840 B/row orig). Per size, in ascending order (DRAM last so it cannot
evict the cache-resident sizes): warmup, then interleaved A/A2 rounds
of the identical kernel on the same data (A/A control + paired ratio),
reps per sample scaled so each sample is ~134M elems except DRAM
(155.6M, 1 rep). Then a pure-read phase at the same footprint:
sequential Simd<i32,32> loads + i32 adds over an i32 array of the same
byte size, 4 accumulators, checksum-gated — a read-only ceiling with
~1 vector add per 128 B, vs the kernel's load+widen+broadcast+
mullw+addw per 32 B of c. Synthetic constant c/scales/d (timing is
data-independent in this branchless kernel; exactness vs scalar f32
formula bit-gated, read checksum vs scalar i64 sum). 3 whole-probe
runs; claim = per-run medians/mins and within-run ratios (siblings
contended overnight, absolutes labelled with loadavg, never compared
across machines).

## Hypotheses

Written before any probe build/run (rule 12, 2026-12-28 ~03:58 IST;
loadavg 3.86/5.57/5.52 at writing).

- H1 exactness: kernel output bit-identical to scalar f32 formula at
  every size (bad_bits=0) and read checksum == scalar i64 sum at
  every size. Why: integer T exact, f32 epilogue order replicated.
- H2 A/A control: paired median t_A/t_A2 within 0.97-1.03 at the
  DRAM size (151936 rows) [VM t1] in at least 2 of 3 runs, else
  cross-size ratios downgrade to inconclusive. Why: s469 pooled A/A
  was 1.0046 under similar stall noise.
- H3 DRAM kernel rate: median 12-17 GB/s orig (15.8-22.4 GB/s
  repacked) at 151936 rows [VM t1]. Why: s469 A min 8.487 ms =
  15.0 GB/s orig / 19.8 repacked; medians under tonight's load sit
  below mins.
- H4 residency curve is flat-ish (compute-bound): kernel GB/s orig
  at 512-4096 rows (0.57-4.52 MB, L2/L3-resident) is only
  1.0-1.6x the DRAM rate [VM t1], i.e. ~18-25 GB/s orig, NOT the
  2.4x L2/DRAM ratio STREAM triad showed (90.08 vs 38.10 GB/s
  [VM t1], perf-roofline). Why: ffn_down cache-ish was
  21.70-21.87 GB/s orig vs token stream ~16 (perf-decode-q6),
  ratio ~1.35.
- H5 pure-read ceiling: read GB/s at DRAM footprint >= 1.5x kernel
  repacked GB/s [VM t1], and read at 0.57-4.52 MB >= 1.8x read at
  DRAM. Why: STREAM triad DRAM 38.10 / L2 90.08 / L3 55.43 GB/s
  [VM t1]; a read-only loop should meet or beat triad counted
  bytes at each residency.
- H6 18.1 MB point (16384 rows, nominally L3-resident in 32 MiB
  shared L3): kernel rate within 0.9-1.3x of DRAM rate [VM t1] —
  sibling contention on shared L3 plus compute bound keeps it near
  the DRAM point, no large L3 step.
- H7 decision gate: if H4+H5 hold (kernel cache/DRAM <= 1.6x while
  read cache/DRAM >= 1.8x and read DRAM >= 1.5x kernel), verdict =
  Q6 decode is per-byte-work-bound, not bandwidth-bound, on this VM:
  further bytes/block slimming is closed (consistent with
  perf-slimq6), headroom lives in ops/elem (maddubs-class or wider
  vectors — both gated/new-row territory, no VNNI here). If kernel
  cache/DRAM > 2.0x, verdict flips: bandwidth-bound, slim/prefetch
  rows reopen. Between 1.6-2.0x: inconclusive, quiet rerun owed.

## Hypotheses checked

Probe built/run after the hypotheses above were written (method
amendments during bring-up, hypotheses untouched: A/A2 dispatched
through a match like s469 after direct calls let mv_e2 inline into
bench_size and run 2.5-4x slower — identical 0xefc-byte bodies after
the fix; read loop uses xor accumulators over hoisted 512-i32 blocks
after i32 adds turned out overflow-checked/scalarized in Rattle
codegen). 3 runs, taskset -c 3 [VM t1], loadavg 4.6-5.7 throughout
(wave18 siblings): absolutes are quota-depressed ~2-4x vs s469's
window and unquotable; within-run and pooled-median ratios are the
claim. `python3 check.py run1.txt run2.txt run3.txt` CHECK PASS.

Pooled (median of per-run medians; best = max sample across runs):

| rows | footprint | kernel GB/s orig med/best | read GB/s med/best | read/kernel_rep (med) |
|---:|---:|---:|---:|---:|
| 512 | 0.57 MB | 6.54 / 10.18 | 18.78 / 87.65 | 2.19x |
| 1024 | 1.13 MB | 6.48 / 10.06 | 18.01 / 73.62 | 2.11x |
| 4096 | 4.52 MB | 6.36 / 9.87 | 17.84 / 75.72 | 2.13x |
| 16384 | 18.09 MB | 4.80 / 5.95 | 8.49 / 15.10 | 1.35x |
| 151936 | 167.74 MB | 4.68 / 7.86 | 9.39 / 18.81 | 1.53x |

Ratios vs DRAM point, pooled medians: kernel cache/DRAM
1.397 / 1.384 / 1.358x (512/1024/4096 rows; per-run 1.32-1.40x in
runs 1-2, 0.92x in run 3 whose DRAM window was quieter), read
cache/DRAM 2.00 / 1.92 / 1.90x (best-sample 3.9-4.7x). Read/kernel
at DRAM per run: 1.53 / 1.50 / 1.53x — the most stable number in
the probe. Ops accounting from disassembly of mv_e: per 32 B of c
(one k step, 32 rows) ~load + vpmovsxbw + vpbroadcastw + 2x
vpmullw + 2x vpaddw (i16x32 = 2 ymm each) vs read's 8 ymm ops per
128 B; kernel does ~3x the vector ops per byte, before scales/d
epilogue.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | bit-exact + checksum | bad_bits=0 all sizes, read ok=true all, 3 runs | held |
| H2 | A/A DRAM 0.97-1.03, >=2/3 runs | 1.002 / 1.010 / 0.999 | held — ratios valid |
| H3 | DRAM kernel med 12-17 GB/s orig | med 4.65-6.95, best 7.86 | failed — quota/sibling load (loadavg 4.6-5.7) depressed absolutes 2-4x vs s469 window; absolutes unquotable tonight, ratios only |
| H4 | cache kernel 1.0-1.6x DRAM, ~18-25 GB/s orig | ratio 1.36-1.40x pooled med; abs 6.4-6.5 med / ~10 best | held on ratio (the claim), failed on absolute (same quota cause as H3) |
| H5 | read DRAM >=1.5x kernel_rep; read cache/DRAM >=1.8x | 1.50-1.53x every run; pooled med 1.90-2.00x (run3 alone 1.28-1.35x, window drift) | held, first clause exactly at the line |
| H6 | 18 MB kernel 0.9-1.3x DRAM | per-run 1.03 / 0.92 / 0.83x, pooled 1.03x | held — no L3 step; shared-L3 contention + compute bound |
| H7 | gate: cache/DRAM <=1.6 + read ratios => work-bound | 1.36-1.40x, read 1.9-2.0x cache/DRAM, 1.53x at DRAM | gate met — verdict below |

## Verdict

**Q6 decode is per-byte-work-bound, not bandwidth-bound, on this
VM.** Giving the kernel L2/L3-resident weights buys only ~1.38x
while the same footprints let a pure-read loop run 1.9-2.0x its
DRAM rate (3.9-4.7x on best samples) and 2.1x the kernel's
repacked rate; at DRAM the read ceiling is a stable 1.53x the
kernel even though this Rattle read loop is itself codegen-limited
(4 ymm vxorps per 128 B — STREAM triad's 38.10 GB/s DRAM [VM t1]
implies true bandwidth headroom is larger still). Consequences:
(1) bytes/block slimming stays closed — a 23% traffic cut cannot
pay when traffic is not binding, consistent with perf-slimq6 /
perf-decode-q6 lohi verdicts; (2) prefetch/cache-blocking rows for
Q6 decode should expect <=~1.4x kernel ceiling even if perfect,
realistically far less; (3) headroom lives in ops/elem — fewer
widen/mull/add steps per byte (maddubs-class i8 dot, wider
vectors, VNNI dispatch s133) — each gated/new-row territory, none
done here. Caveat: tonight's quota contention caps both loops'
absolutes; the verdict rests on ratios (A/A-validated, read/kernel
stable to +-0.03 across runs), and a quiet-VM rerun would sharpen
the cache/DRAM kernel ratio but is not expected to flip the gate
(it would need >2.0x, vs 1.38x measured and ~1.35x implied by
perf-decode-q6 ffn/token in a quieter window).
