# engine-v19-kvauto-threaded (s447)

Port of the s136 threadpool design (`docs/THREADPOOL-DESIGN.md`)
onto the shipped `engine-v19-kvauto` base, adapting the working
`engine-threaded2/transform.py` (v12-based) anchor set to v19.
Candidate only: default `--threads 1`, nothing promoted, no
shipped engine touched. Kinds per s136 table: 0 nib64 dec,
1 r32 dec, 2 orig matvec rows, 3 n4 Q4 pre, 4 tlane Q4 pre,
5 n8 Q6 pre, 6 tlane Q6 pre, 7 rep Q4 pre, 8 rep Q6 pre
(`matmat_rep_q6_n8` when its shape gate holds, else
`matmat_rep_q6`), 9 fused greedy argmax r32 (per-worker
`(val, idx)` slot, ascending-worker smallest-index reduce).
Deviations from s136 to record up front: pool atomics keep
threaded2's `[u64; 7]` padding (not s140 `repr(C, align(64))`
fields) and out/KV buffers are not 64 B-aligned (s136 section 7
deferred; partition boundaries are 64 B offset multiples, so at
worst one boundary cache line is shared per dispatch — a perf
question, not correctness). tlane/rep-q6 `vec![0i32; t_count]`
scratch becomes stack `[i32; 128]` (chunk is restricted to
{32,64,128}, t_count <= 128) per s136 section 6.

## Hypotheses

Written before any s447 build or run. Machine: this VM,
~1.5-CPU shared quota, other agents running; absolutes are
load-dependent, only paired per-round ratios are claims.
Bench: pp128/gen128, default repack chunk128, `--threads 1`
vs `--threads 2`, interleaved order-rotated rounds,
`--min-bytes 1500000 --spin 1000` (s136 defaults), taskset
0-3, load-threads pinned 1 for both so load parallelism does
not confound compute scaling.

- H1 exactness [VM t1/t2]: gen_sha pp128/gen128 identical
  t1 == t2 == f32 pin `6f9867799d6f`; `--kv f16` t1 == t2 ==
  `4a9dee8c4031`; `--prefill orig-drop --chunk 64` t1 == t2
  (exercises kinds 3/5; kind 9 argmax is on the greedy decode
  path in all of these, so 0 argmax id diffs is implied).
  Why: every kind is a pure row partition; per-row
  accumulation order unchanged (threaded2 precedent, s137).
- H2 decode scaling [VM t2/t1 paired]: median paired ratio
  1.10-1.30x, pass line >= 1.10x. Why: s136 H1 (threaded2
  1.31x vs v12 t1, Amdahl s=1.32 -> 1.26x) discounted for
  min_bytes=1.5M leaving wk/wv/wq/wo serial in decode and
  the shared quota; gate/up/down + argmax logits (the
  largest matvec) do parallelize.
- H3 prefill scaling [VM t2/t1 paired]: median paired ratio
  1.15-1.35x, pass line >= 1.15x. Why: s136 H2 (threaded2
  +23-25% paired); prefill work_bytes = weight x t_count, so
  every prefill matmat clears min_bytes and parallelizes;
  serial transpose/attention/quantize caps it below 1.5x.
- H4 sync share [VM t2]: pool dispatch_us_per_call decode
  <= 5 us/call median (spin-gen empty dispatch was 0.144 us
  [VM t2] in s138; descriptor stores + stats atomics add
  some), i.e. dispatch stays < 1% of a ~30 ms decode step
  at ~85 parallel dispatches/step. Wait time is imbalance/
  quota, not sync, and is reported separately.
- H5 build: unproved -O3 pinned compiler succeeds with
  exactly the one known simplify note
  (`attn_head_prefill_simd_f16`, as kvauto); no new
  scalar-epilogue refuse notes from the range rewrites.
  `tools/check_transforms.py` regenerates engine.rt
  byte-identically (transform is anchor-asserted, pure).
- H6 t1 fast path: `--threads 1` spawns no workers and its
  gen_sha equals the kvauto pin (H1); no t1 speed claim vs
  kvauto is made from this bench (no kvauto contender run;
  pool_run serial branch adds descriptor stores + 2 stats
  atomics per matvec, expected < 0.1% — unmeasured here).

## Hypotheses (tuning sweep, added after bench.txt, before sweep)

Decode paired t2/t1 missed H2 at defaults; pool stats show
dispatch 10-22 us/call and wait 137-159 us/call [VM t2], so
probe the two existing knobs before concluding. Sweep:
t1 control, t2 default (spin1000/min1.5M), t2 `--min-bytes 0`,
t2 `--min-bytes 2000000`, t2 `--spin 50000`; 3 order-rotated
rounds, same pp128/gen128 protocol, paired vs same-round t1
and vs same-round t2-default.

- H7: min0 decode vs t2-default paired 0.95-1.05x — wq/wo/
  wk/wv join the parallel set (197 vs 85 dispatches/step)
  but each added dispatch costs ~10+ us sync under quota.
- H8: min2m decode vs t2-default paired 1.00-1.10x — gate/up
  (1.87 MB) go serial, only down+argmax dispatch (57/step);
  threaded2 tune had t2min2m as its best t2 config.
- H9: spin50000 dispatch_us_per_call falls below default
  (workers rarely park) but decode vs t2-default paired
  0.90-1.02x — spinning burns the shared quota main needs.
- Rescue line: any config with decode paired vs t1 median
  >= 1.10x means H2 is reachable at tuned settings on this
  VM; otherwise decode scaling here is quota/bandwidth-bound
  and the verdict waits for unquota'd hardware.

## Hypotheses checked

Exactness (`check.py`/`check.txt`), build (`build.log`),
paired bench (`bench.py`/`bench.txt`, 5 rounds), tuning
sweep (`bench_tune.py`/`bench_tune.txt`, 3 rounds). All
[VM], taskset 0-3, load-threads 1, pp128/gen128.

- H1 held: f32 t1/t2/t4 gen_sha `6f9867799d6f`, f16 t1/t2
  `4a9dee8c4031`, orig-drop chunk64 t1/t2 `6f9867799d6f`;
  128 gen ids each, rc=0. Kinds exercised: 0,1,3,5,7,8,9
  (kind 2 fallback / 4,6 tlane shapes do not occur in
  Qwen3-0.6B Q4_K_M at these flags — unexercised, same
  range-form construction). Argmax kind 9: 0 id diffs
  implied by identical gen ids at t2/t4.
- H2 failed in bench, contradicted by sweep — inconclusive
  on this VM: bench decode paired t2/t1 median 0.988
  ([1.153, 0.915, 0.966, 0.988, 1.015], t1_med 21.18 /
  t2_med 20.59 tok/s [VM t1/t2]) vs sweep t2-default
  median 1.244 ([0.857, 1.281, 1.244]). Load phase swings
  (absolutes jumped ~1.7x mid-sweep; loadavg 1.1-2.4)
  dominate decode scaling at ~1.5-CPU shared quota. No
  decode scaling claim either way; needs unquota'd
  hardware (3450U) or a quiet VM window.
- H3 held: prefill paired t2/t1 median 1.243 in bench
  ([2.031, 1.161, 1.287, 1.243, 0.851], t1_med 42.38 /
  t2_med 50.28 tok/s [VM t1/t2]) and 1.354 for t2-default
  in sweep; every sweep config beat t1 on pp128 in every
  round. Prefill pool works as designed.
- H4 failed: decode dispatch_us_per_call t2 median ~12.6
  in bench (range 3.1-22.0), not <= 5; wait 137-159
  us/call in bench rounds 2-5. Spin1000 almost always
  expires between dispatches, so most dispatches pay the
  parked-check + unpark path under quota contention.
  s138's 0.144 us empty-dispatch figure does not survive
  contact with a loaded shared-quota VM.
- H5 held: unproved -O3 build 893,496 B, exactly one
  simplify note (`attn_head_prefill_simd_f16`);
  `tools/check_transforms.py` 32/32 ok (this candidate
  regenerates byte-identically).
- H6 held as scoped: t1 gen_sha == kvauto pin, no workers
  (par_calls=0); t1-vs-kvauto speed still unmeasured.
- H7 held (borderline, phase-noisy): min0 decode vs
  t2-default paired median 0.956, inside 0.95-1.05;
  dispatch fell to ~1.0-1.5 us/call (back-to-back
  dispatches keep the worker spinning) but wait and quota
  ate the wider parallel set.
- H8 failed: min2m decode vs t2-default paired median
  0.895, below 1.00-1.10. Only 15 dispatches/step survive
  2M (Q6 down in half the layers + argmax; gate/up/down-Q4
  at 1.87 MB go serial), too little parallel work.
- H9 failed: spin50000 dispatch 0.20-0.26 us/call (as
  predicted, workers stay spinning) but decode vs
  t2-default paired median 0.788, below 0.90-1.02 —
  though spin50k absolutes were phase-stable (~28-29
  tok/s) while t2-default swung 19.1 -> 37.2, so the
  paired figure partly measures phase, not spin.
- Rescue line not met reliably: sweep medians vs t1
  (t2def 1.244, min0 1.158, min2m 1.147) nominally clear
  1.10, but the 5-round bench at the same defaults gave
  0.988; cherry-picking the sweep would be dishonest.
  Verdict: candidate is exact and prefill-scaling;
  decode scaling unproven on this VM. Default stays
  `--threads 1`; no promotion (Jon's call).

## Files

- `transform.py` (anchor-asserted, kvauto -> threaded),
  `engine.rt` (generated, 8592 lines), `build.sh`
  (binary to /tmp/s447), `build.log`, `check.py`/`check.txt`,
  `bench.py`/`bench.txt`, `bench_tune.py`/`bench_tune.txt`,
  `ids_pp128.txt`, `run_check_*.txt`, `run_bench_*.txt`,
  `run_tune_*.txt`.

Next: re-bench decode t2/t1 on unquota'd hardware or a
quiet VM window before any default-on discussion; s140
alignment (section 7) and `repr(C, align(64))` pool fields
remain deferred deviations; attention parallelism is the
next lever after the pool (s136 non-goals).
