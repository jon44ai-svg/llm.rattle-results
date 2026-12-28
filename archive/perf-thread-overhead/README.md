# perf-thread-overhead — sync cost per decode dispatch (s138, 2026-12-27)

Machine: **VM, AMD EPYC 9D25, 4 vCPU, ~1.5-CPU shared quota**, gcc
`-O3 -march=native`. Sibling loadavg 3.6–4.1 during runs — absolutes
inflated, paired same-round variant ratios are the claim. Labels:
[VM t1] cpu3, [VM t2] cpu1+3 (distinct L2 pairs, per perf-roofline),
[VM t4] cpu0–3. Run: `sh build.sh && taskset -c 1,3 ./bench 2`.

## Shape being costed

Decode step (profile2, normed 33.333 ms/step [VM t1]): matvec 85.93%
(28.64 ms), attention+rest 14.07% serial. Dispatches/step in
engine-threaded2: **197** (7 matvecs × 28 layers + logits), smallest
wk/wv ≈ 50 µs each (1.47/1.40 ms ÷ 28), q/wo ≈ 100 µs, gate/up/down
≈ 147–155 µs, logits 7.55 ms. Fusing independent groups sharing an
input (qkv, gate+up) cuts this to **113** (4×28+logits) — the floor
without pipelining across the attention/SwiGLU dependencies.

## Empty-dispatch cost, median of 7 order-rotated rounds

| variant | [VM t2] run1 | [VM t2] run2 | [VM t4] |
|---|---:|---:|---:|
| spin-gen (atomic generation) | **0.144 µs** | 1.27 µs (min 0.099) | 2.54 µs (min 0.214) |
| pthread_barrier pair | 45.5 µs | 36.2 µs | 84.0 µs |
| condvar park/wake | 31.8 µs | 40.2 µs | 70.0 µs |
| spawn-per-dispatch | 30.0 µs | 27.1 µs | 80.5 µs |

Spin-gen is **~200–300× cheaper** than any futex/spawn variant
[VM t2 paired]; its run2/t4 medians are quota artifacts (spinning
workers burn the shared 1.5-CPU quota; mins stay ~0.1–0.2 µs).
Consistent with perf-threads (Rattle barrier pair 57–97 µs, C 104 µs
[VM t2], earlier window). With 25/75 µs calibrated work quanta the
wall times inflate ~4–5× for every variant [VM t2] (quota, loadavg
~4) and sync differences are swamped — raw rows in run-*.txt, not
quoted as sync costs. [VM t1] rows are the no-worker baseline only.

Per-step sync total at 197 dispatches: spin-gen ≈ **28 µs/step
(0.09% of step, ~1.0 µs/layer)** vs condvar ≈ 6.3 ms (19%) vs
barrier ≈ 9.0 ms (27%) [VM t2, from medians above]. Futex-per-matvec
alone erases the entire t2 gain; spin is not optional.

## t2 decode ceiling model (Amdahl, profile2 shares)

step(s, sync, n) = 33.333·(0.141 + 0.859/s) + n·sync, where s =
parallel-section speedup. s=1.32 is the s118 DRAM triad scaling
38.10→50.46 GB/s [VM t1→t2]; s=1.5–2.0 assumes kernel-bound Q4
(profile2: 12.6 GB/s, op-bound) scales better than bandwidth.
s133 note: AVX-VNNI-256 ~1.5× AVX2 cache / ~1.3× streaming [VM t1]
shrinks the parallel section first, lowering s's headroom — dispatch
choice and threading multiply, they don't add.

| s | sync | n=197 | n=113 (fused) |
|---:|---:|---:|---:|
| 1.32 | 0.144 µs spin | 37.9 tok/s (1.26×) | 37.9 (1.26×) |
| 1.32 | 5 µs | 36.5 (1.22×) | 37.1 (1.24×) |
| 1.32 | 32 µs condvar | 30.6 (1.02×) | 33.3 (1.11×) |
| 1.5 | 0.144 µs spin | 42.0 (1.40×) | 42.0 (1.40×) |
| 2.0 | 0.144 µs spin | 52.5 (1.75×) | 52.6 (1.75×) |

Modeled, not measured; base 30 tok/s normed [VM t1]. Reality check
bench-fair4 (different sections/windows, indicative): ggml decode
38.95 [VM t1] → 42.84 [VM t2] = 1.10×; engine-threaded2 37.14
[VM t2] vs v12 28.30 [VM t1] = 1.31× — near the s=1.32 spin row,
i.e. sync is already not the binding term in threaded2; bandwidth/
quota is. ggml's smaller t2 gain fits its higher t1 kernel
efficiency (closer to the 1.32× bandwidth ceiling, s118).

## ggml design comparison (repo docs only, no binary)

perf-threads: Rattle std has no threadpool/spin barrier; ggml-style
persistent pool + spin-on-atomic-generation is required, spawn-per-
matvec dead on arrival. engine-threaded2 already implements exactly
that (generation bump, spin-then-park both sides, main = chunk 0,
static row-group partition, `--min-bytes` serial fallback for small
matvecs — bench-fair4 used 1.5 MB). This bench prices that choice:
the spin path costs ~0.1 µs/dispatch [VM t2]; every alternative
costs 27–46 µs and would cap t2 at ~1.0–1.1× modeled.

## Recommendation — sync granularity

1. **Keep per-matvec dispatch (197/step) with spin-gen**; at
   ~0.1 µs it is 0.09% of step — granularity is not the lever.
   Fusing qkv/gate+up to 113 saves ~12 µs/step modeled, only worth
   it if it also helps cache/repack, not for sync.
2. **Spin-then-park with short spin** (threaded2 `--spin 1000`):
   pure spin burns shared quota / phone battery during attention
   gaps (14% serial); park after covering back-to-back dispatches.
3. **Min-bytes threshold stays** for wk/wv-class matvecs on
   quota'd/phone hardware where wake latency, not sync, binds;
   on quiet hardware re-sweep spin/min-bytes before tuning further.
4. Next threading lever is the 14.07% serial section (attention
   10.39% at ctx~191, growing with ctx) and s itself (kernel
   efficiency s133), not dispatch count.

Files: bench.c, build.sh, run-t1.txt, run-t2.txt, run-t2b.txt,
run-t4.txt.
