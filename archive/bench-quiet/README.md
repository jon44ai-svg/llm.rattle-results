# bench-quiet — quiet-VM paired re-bench harness (s185)

The v18 candidates were all benched under sibling contention
(loadavg 4–10 on this 4-vCPU VM): absolutes depressed ~5× and
paired ratios swung ±30–80%, far above their sub-1% ceilings.
No v18 speedup is quotable until re-benched quiet. This harness
is that re-bench; it refuses to produce numbers on a busy box.

## Run

```sh
python3 bench-quiet/quiet_bench.py            # waits for nothing: refuses if busy
python3 bench-quiet/quiet_bench.py --wait 3600  # defer until quiet (poll 30 s)
python3 bench-quiet/quiet_bench.py --candidates v17,fusedrope,argmax --modes both
```

Defaults: all candidates below, rep mode (`--chunk 128`), 7 rounds,
pp128/gen128, pinned `taskset -c 3` [VM t1], sequential, order
rotates each round. Claim = paired same-round ratio vs v17,
median [min, max]; absolutes are context.

Gates (exit codes): admission (start + before every round)
requires loadavg1 ≤ 1.5 **sustained 60 s** (`--sustain`,
sampled every 5 s, breach resets the window; `--wait` bounds
time to first become quiet, sustain added on top) — s227's
attempt 2 showed a transient 1.49 dip admitting a whole
contended round. Within a round the gate is re-checked
instantly before and after every run; a breach aborts (3, no
summary) instead of waiting mid-round and breaking pairing.
`--sustain 0` restores instant admission. Each candidate's
`gen_sha` must be single-valued
across its runs and, at gen128, exactly its expected sha (4) —
`6f9867799d6f` for bit-identical candidates, `4a9dee8c4031`
for the kvf16 modes (numerics changed); builds require zero
`simplify` notes (2), except the kvf16 dirs' one known s149 note
(`attn_head_prefill_simd`). Summary also reports `load_s`
median + paired load ratio vs v17 (parload's claim). `--force` bypasses the load gate for
harness testing only — forced numbers are not quotable.

Builds are generic unproved builds of each dir's committed
`engine.rt` with the pinned compiler
(`~/workspace/openrattle-01736db1/rattle`, override
`OPENRATTLE_ROOT`) into `bench-quiet/bin/`; run logs in
`bench-quiet/runs/`. Both gitignored. Per-dir `build.sh` runs
`transform.py` first — committed `engine.rt` is its output, so
direct build is equivalent (and `engine-v17/build.sh` has a
stale hardcoded path). `--build` forces rebuild.

## Candidates and expected ceilings (profile2 [VM t1])

| candidate | dir | ceiling / expectation |
|---|---|---|
| v17 | `engine-v17` | baseline |
| fusedrope | `engine-v18-fusedrope` | ceil 1.62% pp / 1.01% dec; expect ~0.3–0.6% |
| argmax | `engine-v18-argmax` | ceil ~0.2% dec (sample bucket 0.12%) |
| simdquant | `engine-v18-simdquant` | micro 1.11× quantizer; engine expect ≤0.4% |
| i16fix | `engine-v18-i16fix` | correctness fix; expect ~0% (cost check) |
| fusedgateup | `engine-v18-fusedgateup` | traffic ceil ~0.03%; expect ~0% |
| fusedswiglu | `engine-v18-fusedswiglu` | do-not-ship control; expect negative pp |
| v19topk | `engine-v19-topk` | stack of five; greedy ceil ~sum of parts (temp 1.7–2.1× paired contended is *not* measured by this greedy harness) |
| v19kvf16 | `engine-v19-kvf16` | v19topk + KV f16, numerics changed; claim is short-ctx dec neutrality + half KV bytes (114,688 B/tok) |
| parload | `engine-v18-parload` | parallel load `--load-threads 4`, pinned `3,1,2,0`; paired `load_s` ratio is the claim [VM t4 load], pp/dec context only |
| fullkvf32 | `engine-v19-full-kvflag` | promotion candidate `--kv f32 --load-threads 1`, bit-identical; guards + parload-t1 cost is the claim (s250) |
| combinef32 | `engine-v19-full-combine-strict` | final candidate `--kv f32 --load-threads 1`, bit-identical; guards + parload2-t1 cost is the claim (s266) |
| combinef16 | `engine-v19-full-combine-strict` | same dir `--kv f16 --load-threads 1`, numerics changed; short-ctx dec neutrality + half KV bytes is the claim (s266) |
| optstrictf32 | `engine-v19-optstrict-kvguard` | combine-strict + opt-strict + kv16 guard `--kv f32 --load-threads 1`, bit-identical; guard cost is the claim (s296) |
| optstrictf16 | `engine-v19-optstrict-kvguard` | same dir `--kv f16 --load-threads 1`, numerics changed; kv16 mask+select cost is the claim (s296) |
| parload2t1/t2, parload2 | `engine-v18-parload2` | disjoint-slice load `--load-threads 1/2/4`; paired `load_s` ratio is the claim (s298), pp/dec context |
| fullkvf16 | `engine-v19-full-kvflag` | same dir `--kv f16 --load-threads 1`, numerics changed; short-ctx dec neutrality + half KV bytes is the claim (s250) |
| kvauto | `engine-v19-kvauto` | shapepolicy + `--kv auto --load-threads 1` (cap<T4096 -> f32), bit-identical; decode neutrality is the claim (s320/s332) |
| kvautof16 | `engine-v19-kvauto` | same dir `--kv f16 --load-threads 1`, numerics changed; short-ctx f16 cost is the claim |
| kvautot2/kvautot4 | `engine-v19-kvauto` | `--kv auto --load-threads 2/4`; paired `load_s` ratio is the claim, pp/dec context |

Excluded: `engine-v18-ppl` (scoring mode, not a perf candidate).
Adoption rule of thumb: a candidate earns its complexity only if
its paired median beats 1.000 with min ≥ ~0.998 across 7 quiet
rounds; i16fix is adopted on correctness regardless of ~0% cost.

## Verified 2026-12-27 (under load, by design)

`--selftest` PASS (parser incl. `load_s`, paired-summary math,
candidate dirs exist, kvf16 sha/simplify allowance pinned;
s242: sustained-gate fake-clock sequences — breach resets
window, wait+sustain admission, timeout exit 3 — and per-run
`gate_check` pass/abort/force);
s214 dry-run under loadavg ~8.5 correctly refused (exit 3)
with all 10 candidates in plan;
`--dry-run` under loadavg ~4.9 correctly refused (exit 3) —
see `test.txt`. Attempts 1–4 (s190/s227/s250/s259,
`runs-2026-12-27*.md`) are honest no-runs. **Attempt 5
(s272) completed quiet** [VM t1]: v17 pp 47.86/dec 23.00,
combinef32 paired pp 1.012/dec 1.033 (ranges straddle 1.0:
no regression, gain unsettled), combinef16 paired dec
0.991 (short-ctx neutrality within noise); gen_sha gates
PASS. See `runs-2026-12-27-attempt5.md`. **Attempt 6
(s296+s298) completed quiet** [VM t1]: optstrictf32 paired
pp 1.008/dec 1.033 (no regression), optstrictf16 pp
0.928/dec 0.954 (short-ctx f16 cost real), parload2 load
paired t1 0.888 / t2 0.547 / t4 0.779 (t2 clean win, wide
warm-cache ranges). See `runs-2026-12-27-attempt6.md`.
Attempt 7 (s320) honest no-run; **attempt 8 (s332)
completed quiet** [VM t1]: kvauto paired pp 1.014/dec
1.040 [1.008,1.076], kvautof16 pp 0.941/dec 0.960,
load t1 0.909/t2 0.719/t4 0.858 (wide ranges); gen_sha
PASS. See `runs-2026-12-27-attempt8.md`.
