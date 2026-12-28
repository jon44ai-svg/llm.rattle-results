# kernel-q4-roofline-s479 — Q4_K bandwidth roofline (s479)

Question: is the shipped Q4_K decode kernel (`matvec_nib64_q4` /
`q4_sm_nib64`, r64-nib-x16-u4, 152 B/block repacked vs 144 B/block
orig) bound by memory bandwidth or by per-element instruction work,
and how much headroom does each stage (stream load, nibble extract,
mul-add, scale/min epilogue) leave? Disjoint from s480 (Q6_K
roofline), s470 (Q4 slice-hoist confirm), s483 (repack layout A/B):
this row only decomposes the shipped Q4 form, integrates nothing,
promotes nothing.

Method: standalone C probe (`probe.c`, gcc -O3 -mavx2 only — no
VNNI/maddubs/zmm, verified by disassembly grep in `run.sh`),
AVX2-intrinsic replica of the shipped inner loop (i16x32 = 2 ymm,
same k-split acc_a/acc_b, same epilogue order), exactness-gated
against a scalar oracle on synthetic deterministic data (full
variant bit-identical f32 out). Stage-stripped variants on the
identical u-array footprint:

- `full` — shipped form replica incl. scale/min/d/dmin epilogue.
- `full2` — identical copy, A/A noise control.
- `load` — 32 B loads + byte-add into 4 independent accumulators
  only: streaming ceiling for the same u bytes.
- `extract` — load + cvt u8->i16 + and/shift nibble extract +
  i16 adds, no mul, no activation splat.
- `noextract` — load + cvt + splat + mul-add both parities on the
  unextracted value (removes and/shift: 4 of ~16 ymm instr/k-step).
- `noepi` — full inner loop, accumulators persist across subblocks,
  no scale/min widen/epilogue (timing only, not exact).

Footprints (u array): 256 KiB (L2), 4 MiB (L3), 64 MiB (DRAM);
blocks=4 (cols 1024) throughout, 64-row groups. Interleaved
rounds with rotating variant order, `taskset -c 3` [VM t1];
paired ratio vs `full` in the same round is the claim (sibling
contention expected overnight; absolutes labelled and treated as
contention-sensitive). Rates reported orig-equivalent GB/s
(144 B/block) and Gelem/s. Priors: perf-decode2 stream full
13.48–13.97 GB/s orig [VM t1] quiet, attn_q 14.74–15.02;
perf-roofline DRAM triad 38.10 GB/s [VM t1], L2 triad 90.08,
L3 triad 55.43; ggml Q4 vec_dot bar ~11.4 GB/s orig (CLAUDE.md).

## Hypotheses

Written before any build/run of this probe (rule 12). Never edit
this section after results exist.

- H1 exactness: `full` f32 outputs bit-identical to scalar oracle
  (same S/M integers, same epilogue order) on synthetic data
  [VM t1]. Why: replica mirrors shipped accumulation exactly.
- H2 A/A control: paired `full2/full` median within 0.97–1.03 at
  every footprint [VM t1]. Why: identical code; a larger deviation
  indicts the bench window and downgrades H3–H6 to inconclusive.
- H3 bandwidth headroom: paired `load/full` median >= 2.0 at
  64 MiB [VM t1] (load orig-equiv >= ~28 GB/s if full is near its
  quiet 13.5–14). Why: DRAM triad 38.10 GB/s [VM t1] vs kernel
  ~13.5–14 orig; repacked traffic is only 152/144 = 1.056x orig.
- H4 cache insensitivity: `full` Gelem/s at 256 KiB / `full` at
  64 MiB median ratio <= 1.40 [VM t1], despite L2 triad being
  ~2.4x DRAM triad. Why: if instruction-bound, residency buys
  little; attn_q (L2-ish) was only ~7% above stream in
  perf-decode2.
- H5 stage prices at 64 MiB, paired vs `full` [VM t1]:
  `extract` 1.25–1.90x (mul+splat removal), `noextract`
  1.08–1.32x (and/shift are 4/~16 ymm instr per k-step),
  `noepi` 1.02–1.14x (epilogue is per-subblock, inner is
  32 k-steps). Why: instruction-count shares of the shipped loop
  (load1+cvt2+splat1+and2+shift2+mul4+add4 = 16 ymm/k-step).
- H6 decision: if H3 and H4 hold, Q4 decode is instruction-bound,
  not bandwidth-bound: bandwidth roofline headroom >= 2x, and the
  next Q4 lever is ops/elem (VNNI/maddubs trust-gated, or a
  portable form with fewer ymm instr/elem), not streaming/layout.
  Prediction: H3+H4 hold; no portable layout change is justified
  by bandwidth alone.

## Hypotheses checked

Runs `run1.txt`–`run4.txt` [VM t1, taskset -c 3], 15 interleaved
rotating rounds/size. Overnight sibling contention was severe
(loadavg 2.2–6.4 on 4 vCPU / ~1.5-CPU quota): absolutes are
3–9x below quiet priors and **unquotable**; within-round paired
medians vs `full` are the claim. Codegen note: run1 used array
accumulators (stack-resident inner accs in disassembly), run2
named stage accs only; run3/run4 are the final named-variable
form for both `full` and stages (inner accs in ymm registers,
verified in disassembly) and are the runs quoted below. Run1/2
kept for the trail; their paired directions agree.

Paired medians vs `full`, 64 MiB (DRAM) [VM t1 contended]:

| variant | run3 | run4 |
|---|---:|---:|
| full2 (A/A) | 0.977 | 0.997 |
| load | 1.820 | 1.800 |
| extract | 2.032 | 2.276 |
| noextract | 2.047 | 1.639 |
| noepi | 1.823 | 1.531 |

At 4 MiB run4 paired medians are larger (load 7.67, extract
3.41, noextract 2.75, noepi 1.79 [VM t1 contended]) — cache
residency removes the shared-DRAM term that compresses the
64 MiB ratios. `extract` paired > `load` paired at 64 MiB in
both final runs: under sibling streaming, the load-only variant
is itself DRAM-contended, so it understates the quiet ceiling;
the analytic ceiling below is the cleaner H3 evidence.

Analytic roofline: inner loop 16 ymm instr/k-step per 64 weights
= 0.250 ymm/elem; epilogue ~76 ymm per subblock-j (2048 elem,
incl. 16 `vpmullo_epi32` + ~24 widen/shuffle ops) = 0.037
ymm/elem; total ~0.29 ymm/elem. Quiet shipped stream
13.48–13.97 GB/s orig (perf-decode2) = 24.0–24.8 Gelem/s
[VM t1], i.e. ~7.0 G ymm instr/s — instruction-port territory,
while DRAM triad 38.10 GB/s [VM t1] (perf-roofline) is
67.7 Gelem/s orig-equiv, 2.7–2.8x the kernel's quiet rate.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | full bit-identical vs oracle | EXACT PASS, 192/192 f32, every run; checksums stable per size/variant | held |
| H2 | A/A paired median 0.97–1.03 | 64 MiB: 0.977 / 0.997 (run3/run4); ranges wide under contention | held (median) |
| H3 | load/full >= 2.0 at 64 MiB | paired 1.82 / 1.80 contended; analytic triad/kernel-quiet 2.7–2.8x | **failed as measured** under contention; held analytically — load variant is itself DRAM-contended, quiet rerun owed for the paired form |
| H4 | full 256KiB/64MiB <= 1.40 | run1–3: 0.96–1.12; run4: 0.53 (sizes run sequentially, load drifted between phases) | held in run1–3; run4 size ratio invalid by design flaw (sizes not interleaved) |
| H5 | extract 1.25–1.90, noextract 1.08–1.32, noepi 1.02–1.14 at 64 MiB | extract 2.03–2.28, noextract 1.64–2.05, noepi 1.53–1.82 | **failed** — every stage costs more than its instruction share; epilogue especially (predicted <=1.14, measured 1.53–1.82): shuffle-port widen ops + `vpmullo_epi32` + meta traffic/register pressure around the j boundary, not raw instr count, price the epilogue |
| H6 | instruction-bound, BW headroom >= 2x, next lever ops/elem | H4 + analytic ceiling + stage prices all point compute/epilogue-bound; paired load ratio compressed by shared DRAM | held qualitatively; exact headroom number needs a quiet window |

What it changes: Q4_K decode bandwidth roofline is not the
binding constraint — cache residency buys ~nothing (H4),
analytic DRAM headroom is ~2.7x, and removing any compute stage
buys 1.5–2.3x paired even at DRAM footprint. The surprise is
the epilogue: scale/min widen+mul is the single most expensive
stage per instruction, so a portable epilogue diet (fewer
widen/shuffle ops, cheaper S/M scaling) is a candidate lever
alongside ops/elem inner-loop forms (VNNI/maddubs remain
trust-gated; nothing here uses them — disassembly grep clean).
Caveat: C replica codegen != Rattle codegen in epilogue
scheduling, so stage prices are form-level, not shipped-binary
exact; a quiet-window rerun (paired load/full + interleaved
sizes) is owed before quoting headroom as a number. Nothing
integrated or promoted; shipped `engine-v19-kvauto` untouched.
