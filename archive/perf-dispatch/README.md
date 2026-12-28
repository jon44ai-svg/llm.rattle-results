# perf-dispatch — AVX2 vs AVX-VNNI vs AVX512-VNNI dot loops (s133, 2026-12-27)

Design: `DESIGN.md`. This file: the microbench and its numbers.
Every number below is **[VM t1]** (AMD EPYC 9D25, flags verified in
`/proc/cpuinfo`: `avx2`, `avx_vnni`, `avx512f/bw/vl`, `avx512_vnni`;
4 vCPU presented, ~1.5-CPU quota; gcc 13.3). Never compare these
numbers to numbers from another machine.

## What was built

`dispatch_bench.c` — one generic x86-64 binary, three kernels behind
per-function target attributes, runtime dispatch via
`__builtin_cpu_supports` (the ladder `DESIGN.md` proposes):

| path | inner loop | width |
|---|---|---|
| `avx2-maddubs` | `vpmaddubsw` + `vpmaddwd` | 256-bit |
| `avx-vnni-256` | `vpdpbusd` | 256-bit |
| `avx512-vnni-512` | `vpdpbusd` | 512-bit |

Shape mirrors decode matvec: R weight rows × 1024 cols, one shared
activation row reused per row. `u` = unpacked Q4 values 0..15,
`q` = Q8_K activations −127..127 (same contract as
`crates/q4k-asm`). Nibble unpack, scales, and the f32 epilogue are
excluded on purpose: this isolates the dot-instruction choice, which
is what dispatch picks. It is a ceiling for the dot portion only,
not a matvec prediction.

Two regimes: cache-resident weights (2048 rows, 2 MiB `u`,
prefill-like reuse) and streaming weights (131072 rows, 128 MiB `u`,
decode-like read-once). Variants interleaved round-robin, 15 rounds,
`taskset -c 0`, median reported. First runs may have shared the VM
with a parallel bench; Jewel then re-ran sequentially twice
(`run-seq1.txt`, `run-seq2.txt`) and the conclusions held with
slightly better absolutes. Ranges below span all 6 runs.

Run: `bash build.sh && taskset -c 0 ./dispatch_bench`

## Correctness

All three paths checksum-identical to the scalar oracle, every
round, both regimes (`ALL CHECKSUMS MATCH`). Disassembly confirms
`vpdpbusd %ymm*`, `vpdpbusd %zmm*`, and `vpmaddubsw` in the binary.

## Timing [VM t1]

Cache-resident (2 MiB `u`, 200 passes/round):

| path | Gelem/s | GB/s packed-equiv* |
|---|---:|---:|
| avx2-maddubs | 26.5–30.0 | 14.9–16.9 |
| avx-vnni-256 | 40.8–44.0 | 23.0–24.8 |
| avx512-vnni-512 | 46.1–49.0 | 25.9–27.6 |

Streaming (128 MiB `u`, 2 passes/round):

| path | Gelem/s | GB/s packed-equiv* |
|---|---:|---:|
| avx2-maddubs | 26.2–29.2 | 14.7–16.4 |
| avx-vnni-256 | 33.8–39.5 | 19.0–22.2 |
| avx512-vnni-512 | 15.9–18.7 | 8.9–10.5 |

\* Packed Q4_K is 144 B / 256 elem = 0.5625 B/elem. The bench reads
unpacked `u` (1 B/elem) plus cached `q`, so packed-equiv GB/s is
the engine-equivalent weight rate at that element rate, not bytes
this bench moved.

## Reading [VM t1]

- **AVX-VNNI 256 is ~1.5× the AVX2 maddubs loop cache-resident and
  ~1.3× streaming.** One `vpdpbusd` replaces maddubs+maddwd+add.
  This is the single biggest dot-loop win available on this VM.
- **AVX512-VNNI 512 is only ~1.12× over 256 cache-resident, and
  ~0.47× streaming** — reproducibly ~2× *slower* than 256-bit VNNI
  when weights stream from DRAM on this VM. Cause not isolated
  (hypervisor zmm handling, quota accounting, and frequency behavior
  are all candidates; the per-row horizontal reduce is the same in
  both regimes, so it does not explain the streaming gap). Whatever
  the cause, "widest available" is the wrong dispatch rule here.
- Decode is the streaming regime, so on this VM the dispatch order
  that matters is AVX-VNNI-256 first. ggml's zen4 backend presumably
  already knows this class of tradeoff; engine-v17 (portable SIMD,
  52.8% prefill / 75.1% decode vs ggml [VM t1], `bench-fair5/`) has
  none of these paths yet.
- Dot-only rates are a ceiling: unpack + scales + epilogue sit on
  top in a real kernel (s121/s122), and will compress these ratios.
