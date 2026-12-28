# perf-roofline — STREAM-like bandwidth roofline + cache sizes (s118, 2026-12-27)

Machine: **VM, AMD EPYC 9D25 126-Core (KVM guest), 4 vCPU presented,
~1.5-CPU shared quota**, AVX2 + AVX-VNNI + AVX512-VNNI (full AVX-512:
f/dq/cd/bw/vl). gcc 13.3.0 `-O3 -march=native`. Every bandwidth below is
labelled **[VM t1]** (1 thread, pinned cpu3 — same CPU as bench-fair5) or
**[VM t2]** (2 threads, pinned cpu1+cpu3, aggregate). GB/s = 1e9 B/s,
STREAM-counted bytes (copy/scale 16 B/elem, add/triad 24 B/elem;
write-allocate traffic is extra, uncounted — no NT stores in the binary,
checked by disassembly).

**Sequential re-run numbers**: tables below are Jewel's sequential
re-run of `run.sh` (no parallel bench; medians of 21 samples per point).
Earlier parallel-load runs gave DRAM triad medians of 35.5 / 29.6 /
40.3 GB/s [VM t1] and 45.9 / 45.9 / 49.9 GB/s [VM t2]; the sequential
run gives 38.10 GB/s [VM t1] / 50.46 GB/s [VM t2], inside that spread.
Quota throttling still shows in the min column (samples dip to
~9–20 GB/s [VM t2] at some sizes) — quote medians, not best-of. Also note
bench-fair5 ran on a host presenting as EPYC 9D64 while this VM presents
9D25, so ratios against bench-fair5 below are indicative across VM hosts,
not same-window pairs — never compare across machines for a verdict.

## Cache topology (sysfs + lscpu, recorded in env.txt / results-*.txt)

- L1d 48 KiB, L1i 32 KiB, L2 1 MiB — each **shared by a vCPU pair**
  (shared_cpu_list 0-1 and 2-3), despite lscpu reporting 1 thread/core.
  That is why t2 pins cpu1+cpu3 (distinct L1/L2 domains); cpu2+cpu3
  would share L1/L2 and understate t2 cache bandwidth.
- L3 32 MiB, shared by cpus 0-3. Line size 64 B throughout.

## Results, median GB/s (21 samples; min/max in results-t1.txt / results-t2.txt)

Per-array size; each thread owns its own a/b/c arrays, so triad working
set per thread is 3× the array size and residency is per-core at both
thread counts. t2 aggregate working set is 2× the per-thread figure.

| array KiB | triad WS/thread | residency | copy [VM t1] | scale [VM t1] | add [VM t1] | triad [VM t1] | copy [VM t2] | scale [VM t2] | add [VM t2] | triad [VM t2] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 24 KiB | L1d | 176.16 | 197.46 | 227.48 | 227.02 | 166.07 | 240.25 | 451.51 | 452.39 |
| 64 | 192 KiB | L2 | 89.49 | 88.15 | 90.32 | 90.08 | 174.04 | 169.64 | 174.54 | 174.46 |
| 512 | 1.5 MiB | spills L2 → L3 | 68.71 | 66.99 | 53.43 | 53.51 | 140.90 | 134.35 | 103.88 | 104.42 |
| 4096 | 12 MiB | L3 | 44.70 | 52.09 | 48.45 | 55.43 | 88.14 | 92.42 | 82.27 | 84.35 |
| 16384 | 48 MiB | spills L3 | 50.51 | 47.57 | 43.70 | 43.77 | 61.42 | 62.47 | 57.96 | 60.90 |
| 65536 | 192 MiB | DRAM | 40.50 | 38.70 | 38.15 | 38.10 | 49.57 | 49.10 | 48.45 | 50.46 |

Checksum verified after warmup and after timing at every size
(a=1, b=3, c=10 per element exactly; PASS in both raw files), so no
kernel was optimized away. Copy is a plain vector loop, not memcpy
(`-fno-tree-loop-distribute-patterns`; verified no memcpy/memmove call
in the binary — without the flag gcc substitutes memcpy and copy
measured glibc instead, e.g. 140.47 GB/s [VM t1] at 8 KiB).

## Interpretation

**Decode is not DRAM-bandwidth-bound on this VM — for ggml or for us.**
Qwen3-0.6B Q4_K_M is 372.65 MiB ≈ 0.391 GB (bench-fair5); decode streams
essentially all of it per token (tied embedding is read in full by the
output head; only the input embedding row is spared, KV reads add a
little). At the DRAM triad rate of 38.10 GB/s [VM t1] that is a ceiling
of **~97 tok/s [VM t1]** (76–103 tok/s [VM t1] across the earlier
contended runs). Against that: ggml decode 37.89 tok/s [VM t1]
(bench-fair5, 9D64 host — indicative only) is an effective
~14.8 GB/s [VM t1], ~39% of the triad ceiling [VM t1]; engine-v17
decode 28.45 tok/s [VM t1] is ~11.1 GB/s [VM t1], ~29% of ceiling
[VM t1]. The CLAUDE.md ggml vec_dot bar (~11.4 GB/s Q4_K, ~13.8 GB/s
Q6_K) is likewise only ~30% / ~36% of DRAM triad [VM t1]. So raw
bandwidth does not forbid beating ggml decode by a wide margin here —
even 2× ggml decode would need only ~29.6 GB/s [VM t1] effective. What
binds decode is per-byte kernel work (dequant + dot arithmetic, small
matvec latency/overhead), not the memory system. Two honest caveats:
triad counted bytes understate actual traffic (write-allocate adds
~8 B/elem), so the counted ceiling is if anything conservative for
read-mostly weight streaming; and a repacked weight layout larger than
the file (cf. orig-drop RSS ~873 MB [VM t1] in bench-fair5) raises
bytes/token above 0.391 GB and lowers the ceiling proportionally.

**Prefill is compute-bound, full stop.** At chunk 128 the weight traffic
amortizes to ~3.05 MB/token, a bandwidth ceiling of ~12,500 tok/s
[VM t1] at 38.10 GB/s [VM t1]; ggml pp128 at 122.01 tok/s [VM t1]
(bench-fair5) uses ~0.37 GB/s [VM t1] of weight traffic. Bandwidth only
starts to bind near chunk 1 (i.e. decode). Prefill gains must come from
arithmetic throughput and kernel efficiency (vector width, VNNI — s133),
not from streaming weights faster. What cache bandwidth does buy
prefill is tile reuse: L2 triad 90.08 GB/s [VM t1] / 174.46 GB/s
[VM t2] and L3 triad 55.43 GB/s [VM t1] / 84.35 GB/s [VM t2] are the
rates a weight tile re-read across a chunk can be fed at.

**Threading decode buys little bandwidth here.** DRAM triad scales
38.10 → 50.46 GB/s from [VM t1] to [VM t2] (1.32×), ceiling
~97 → ~129 tok/s, before any synchronisation cost (perf-threads found
per-matvec sync on this VM expensive). Cache-resident sizes scale
better (L2 triad 90.08 [VM t1] → 174.46 GB/s [VM t2], ~1.9×; L3 triad
55.43 [VM t1] → 84.35 GB/s [VM t2], ~1.5×), so the weak DRAM scaling
is the memory path / quota, not the cores. On this VM, single-thread
kernel efficiency is worth more than a second decode thread.

**Cache cliffs are where sysfs says they are.** Triad falls
227.02 (L1) → 90.08 (L2) → 53.51 (L2 spill) → 55.43 (L3) → 43.77
(L3 spill) → 38.10 GB/s (DRAM), all [VM t1]. Per-core L3 bandwidth
(55.43 GB/s [VM t1]) is only ~1.5× DRAM, so keeping a hot subset in L3
helps modestly; the 0.391 GB weight set cannot reside there anyway.

## Method / files

- `roofline.c` — copy/scale/add/triad, per-thread arrays, barrier-synced
  samples charged at the slowest thread, median of 21, ~256 MiB counted
  traffic per sample per thread, threads self-pin to successive CPUs in
  the caller's affinity mask, cache topology read from sysfs into the
  output, exact checksum gate.
- `run.sh` — builds (gcc -O3 -march=native), records env.txt
  (date/loadavg/quota/affinity/label/topology/lscpu), then pinned t1/t2
  runs into results-t1.txt / results-t2.txt. Whole run ~11 s. Pin
  selection is topology-aware (s692): if cpus 1 and 3 are in the affinity
  mask (the VM) it runs exactly `taskset -c 3 ./roofline 1` [VM t1] and
  `taskset -c 1,3 ./roofline 2` [VM t2]; otherwise (e.g. Colab free CPU,
  2 vCPUs 0–1) pins derive from the affinity mask — t1 = first cpu,
  t2 = first two — and never fail on a missing cpu. Set
  `BENCH_LABEL="[Colab]"` to label the machine (default `[VM]` only with
  VM pins, else `[local]`). Non-VM t2 may land on SMT siblings, not
  distinct cores, so it is not comparable to [VM t2]; the run prints
  that caveat.
- Caveats: ~1.5-CPU shared quota (medians + sequential re-run are the
  mitigation; absolutes still move run to run, see spread above); hypervisor-reported frequency not trusted,
  so no per-cycle claims; f64 STREAM kernels measure the memory system,
  not dequant arithmetic — that gap is exactly the interpretation above.
