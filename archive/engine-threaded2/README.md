# engine-threaded2 — v12 + persistent pool, decode row-groups + prefill row tiles (2026-12-27)

`../engine-v12/engine.rt` copied via `transform.py` (anchor-asserted,
regenerates `engine.rt`); persistent worker pool partitions matvec/
matmat by row-group/tile units. Unproved build, nothing published,
nothing outside this dir edited.

Run: `bash build.sh && ./engine_threaded2 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
--ids "$(tr ' ' ',' < ids_pp128.txt)" --gen 128 --prefill orig-drop
--chunk 64 --threads 2` (`--threads 1..8` default 1, `--spin 1000`,
`--min-bytes 0`). `bench.py` (MODE=orig|rep) interleaved pp128gen128;
`check.py` bit-identical gate.

## Design

- Workers spawned once (`std::thread::spawn`, Arc<Pool>), main
  computes chunk 0. Static equal unit chunks; per-row accumulation
  order unchanged. Generic job descriptor (kind + raw pointers in
  atomics): decode kind0 nib64 Q4 (64-row groups), kind1 r32 Q6
  (32-row groups), kind2 orig-layout matvec rows (fallback + orig
  prefill logits); prefill kind3 n4 Q4 (4-row tiles), kind4/5 tlane
  Q4/Q6 (rows), kind6 rep Q4 (64-row groups), kind7 rep Q6 (32-row
  groups). Every kernel body became `*_range(u0,u1)` verbatim except
  loop bounds and prefill zeroing only its own out slice; scratch
  (wu_all/wc_all/tlane arrays) is per-worker by construction.
- Dispatch: main writes descriptor, bumps atomic generation (SeqCst),
  unparks workers only if any parked (parked counter), computes
  chunk 0, spins `spin` on `done` then parks; last worker unparks
  main. Workers spin `spin` on generation (covers back-to-back
  Q→K→V / gate→up), then `park()` so attention/argmax gaps burn no
  quota. SeqCst Dekker pairs on both park paths (engine-threaded
  missed-unpark deadlock fix carried over).
- All decode matvecs parallelize by default (min_bytes=0): 197
  dispatches/step (7×28 layers + logits), smallest wk/wv 32 r32
  groups. Prefill 196 matmats/chunk. Attention, norms, quantize,
  transpose/residual, argmax stay serial (Amdahl bound).
- Pool stats every run, split decode/prefill: par/ser calls, MB
  (prefill MB = weight bytes × t_count), wall, GB/s, dispatch
  µs/call, wait µs/call.

## Correctness gate: PASS — bit-identical at 1/2/4 threads

- Q1 --debug gen40 (stops 10), repack chunk128 + orig-drop chunk64,
  t1/t2/t4 each vs same-flags v12 log in this dir: full stripped-log
  diff PASS (gen ids, text, top5, checksum
  `-18188490943612.0820312500`, gen_sha `1b5d1aac0789`) — `check.py`.
- Bench pp128gen128 gen_sha identical across v12/t1/t2/t4 (below).
  Row-group partitioning changes no per-row math: exact equality.

## Bench

TBD

## VM quota caveat (explicit)

4 vCPU presented, runtime CPU quota ~1.5 shared CPUs
(`sharedCpuMillis=1500`) shared with other agents. Absolute tok/s
here is far below v12's recorded pp58/dec30 [VM t1] (load from
concurrent agents); only paired per-round ratios within a bench
table are claims. cpu/wall caps ~1.5 no matter the thread count, so
t4 scaling on this VM is a quota artifact — do not extrapolate to
unquota'd hardware (3450U 4C/8T), where t4 should scale further;
that remains unmeasured.

## Files

- `engine.rt` (generated, 6313 lines), `transform.py`, `build.sh`,
  `engine_threaded2`, `bench.py`, `check.py`, `ids_pp128.txt`,
  `ids_q1.txt` (copied from engine-v12)
- `run_q1_{rep,orig}_t{1,2,4}.txt`, `run_q1_{rep,orig}_v12.txt`,
  `bench_orig.txt`, `bench_rep.txt`,
  `run_pp128gen128_{orig,rep}_{v12,t1,t2,t4}_*.txt`

Next: re-bench t2/t4 + spin/min-bytes sweep on unquota'd hardware;
parallel attention/transpose if prefill Amdahl binds there.
