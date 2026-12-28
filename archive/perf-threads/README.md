# perf-threads: Rattle threading probe + fair ggml baseline (2026-12-26)

## VM CPU
- nproc=4, Cpus_allowed 0-3, available_parallelism=4
- AMD EPYC 9D64 88-Core (KVM guest, family 25 model 160), 1 thread/core as presented
- Flags: avx, avx2, fma, f16c, avx512f/dq/cd/bw/vl, avx512_vnni, avx512_vbmi2,
  avx512_bf16, vaes, vpclmulqdq (no plain `vnni` flag; VNNI via avx512_vnni)
- CAVEAT: runtime CPU quota ~1.5 shared CPUs and other agents were running
  (load 0.4-9.5 during measurements). Thread spawn/barrier costs below are
  VM-scheduler-dominated: a C/pthread control (`control.c`) shows the same
  magnitudes. Scaling numbers are noisy lower bounds, not clean hardware truth.

## Rattle stdlib threading surface (openrattle-01736db1/rattle/library)
- `std::thread`: `spawn`/`spawn_with_stack` (JoinHandle::join), `spawn_detached`,
  `join(first, second)` (one new thread + current), `scope(|s| s.spawn(...))`
  scoped threads that may borrow, `Builder`, `available_parallelism`, `park`,
  `sleep`, `yield_now`, thread locals. Join waits via futex (`intrinsics::wait`).
- `std::sync`: `Barrier` (futex-based, reusable; waiters sleep, leader wakes all),
  `Mutex`/`RwLock`/`Condvar`, `Arc`, `Once`/`OnceLock`/`LazyLock`, `promise`.
- `core::sync::atomic`: `Atomic<T>` family (AtomicU32/Usize/Ptr used in std),
  `Ordering`, fences. No spin-loop helper / thread pool in std.
- Implication: no ggml-style spin barrier out of the box; a persistent pool must
  either pay futex wake latency per matvec or spin on an atomic generation
  counter (buildable: core atomics + `core::hint::spin_loop` both exist).

## Probe (probe.rt, unproved -O3, build.sh; synthetic weights)
Synthetic packed-nibble weights (0.5 B/elem, scalar unpack dot vs f32 x) at
real Qwen3-0.6B shapes (verified in GGUF: blk.0.attn_q 2048x1024 type12=Q4_K,
token_embd 151936x1024 type14=Q6_K). Modes: spawn-per-matvec via
`thread::scope` (main = partition 0) vs persistent workers + `Barrier`
(2 waits/matvec). Checksums identical across thread counts/modes.
Raw output: probe-run.txt (2 runs). Ranges across the 2 runs:

### Empty-work overhead per matvec (us)
| threads | Rattle scope spawn+join | Rattle barrier pair | C pthread spawn+join | C barrier pair |
|---|---|---|---|---|
| 2 | 401-3354 | 57-97 | 1083 | 104 |
| 4 | 2299-3559 | 241-291 | 3310 | 552 |
| 8 | 5303-5367 | 508-951 | 5592 | 448 |

### blk.0.attn_q 2048x1024 (1.05 MB synthetic, 300 reps) us/matvec
| threads | spawn mode | pool mode |
|---|---|---|
| 1 | 11116-12291 | 6394-9410 |
| 2 | 11017-11677 (1.01-1.05x) | 10671-10972 (0.58-0.88x) |
| 4 | 9354-10661 (1.15-1.19x) | 7760-11716 (0.55-1.21x) |
| 8 | 9688-10973 (1.12-1.15x) | 8032-8356 (0.80-1.13x) |

### token_embd 151936x1024 (77.8 MB synthetic, 5 reps) us/matvec
| threads | spawn mode | pool mode |
|---|---|---|
| 1 | 853027-915597 | 444773-1037239 |
| 2 | 338298-623368 (1.37-2.71x) | 330758-775860 (1.34x) |
| 4 | 399694-522000 (1.63-2.29x) | 340223-480973 (1.31-2.16x) |
| 8 | 223800-378958 (2.25-4.09x) | 282979-519653 (1.57-2.00x) |

Read: on this VM, per-matvec sync (0.05-5 ms) swamps small matvecs; even the
scalar attn_q matvec (~6-12 ms here) gains ~nothing reliably at 2-8 threads,
and the huge embd matvec gains only ~1.3-2x at 4 threads. This is consistent
with the ~1.5-CPU quota + contention, NOT evidence about Jon's 3450U (4C/8T,
no quota) where ggml-style threading normally scales. Re-run on quiet hardware
before drawing engine conclusions. Design takeaway that does transfer:
spawn-per-matvec is dead on arrival (ms-scale even in C here; ~10-50 us on
normal Linux still too much for ~200 matvecs/token) — persistent pool with
spin/atomics barrier is required, same as ggml.

## ggml baseline (llama.cpp)
- No llama-cli/llama-bench binary existed on VM; source at ~/workspace/llama.cpp
  commit 2d190d496. Built llama-bench only:
  `cmake -B build-perf -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF`
  then `cmake --build build-perf --target llama-bench -j4` (~2-4 min under load).
  (First build's bin/ artifacts vanished mid-task — likely a concurrent agent;
  rebuilt, see llama-rebuild.log.)
- Bench: see llama-bench.txt (filled below).
