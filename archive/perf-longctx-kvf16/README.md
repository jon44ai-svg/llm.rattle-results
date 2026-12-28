# perf-longctx-kvf16 — long-ctx KV-f16 paired bench (s231, 2026-12-27)

**Partial result, wrapped at the run's usage stop.** ctx2048 got
2 paired rounds (AB/BA, trimmed from 3); ctx4096 got 1 paired
round (round 2 killed mid-prefill). All numbers **[VM t1]**
`taskset -c 3`, greedy gen32 (EOS at 18, so 17 decode steps),
prompt = `engine-v17/ids_pp128.txt` repeated, `--chunk 128`,
fresh process per run, order rotates. Contenders built fresh
from committed `engine.rt` (unproved -O3, pinned compiler):
v17 f32 KV (747,392 B, 0 simplify notes) vs `engine-v18-kvf16`
f16 KV (760,120 B, 1 known `attn_head_prefill_simd` simplify
note, s149). Model sha256 `ac2d9771…524a` re-verified.
Smoke pp128/gen16: gen_sha identical both (`a029403d25f2`).

**Contention caveat (severe):** sibling agents drove loadavg
0.6–15.5 and MemAvailable 0.21–5.9 GB during the sequence
(`bench.py` has a memory guard so ctx4096 f32 cannot OOM
siblings; waits are in the logs). Absolutes are 5–30x below
quiet-VM values and **unquotable**; paired same-round ratios
are the only claim, and even those straddle load-regime
changes inside a round (noted per round). Quiet rerun still
owed — this does not settle adoption decision 2 alone.

## ctx2048 (2 paired rounds, `bench_pp2048.txt`)

| round/order | contender | pp tok/s [VM t1] | dec tok/s [VM t1] | RSS KiB | wall s |
|---|---|---:|---:|---:|---:|
| 1 AB | v17f32 | 2.76 | 0.99 | 927,192 | 779.8 |
| 1 AB | kvf16 | 3.40 | 4.04 | 697,696 | 622.3 |
| 2 BA | kvf16 | 6.34 | 2.65 | 697,828 | 338.2 |
| 2 BA | v17f32 | 8.30 | 2.37 | 927,048 | 262.2 |

Paired kvf16/f32: pp ratios **1.232, 0.764** (median 0.998);
dec ratios **4.081, 1.118** (median 2.599, **untrusted** —
round 1 f32 decode ran under peak load, kvf16 decode as load
cleared; 17-step sample). RSS delta **−229,496 / −229,220 KiB**,
matching s149's −229 MB and the KV formula (cap 2080:
455.0 → 227.5 MiB). gen_sha identical all 4 runs
(`d58d6e2e9553`, EOS 18 — same continuation as s163).
Honest read: ctx2048 speed is **unresolved under this
contention** (pp ratios straddle 1.0 by load regime, not by
contender); memory halving exact. Consistent with s149's
ctx2048 pp-positive/dec-neutral direction, adds no precision.

## ctx4096 (1 paired round, `bench_pp4096.txt`)

| round/order | contender | pp tok/s [VM t1] | dec tok/s [VM t1] | RSS KiB | wall s |
|---|---|---:|---:|---:|---:|
| 1 AB | v17f32 | 5.97 | 4.71 | 1,386,904 | 697.8 |
| 1 AB | kvf16 | 7.29 | 5.41 | 928,164 | 568.6 |

Paired kvf16/f32: pp **1.221**, dec **1.149** [VM t1
contended, n=1 pair]. Load fell during the round (start
5.61 → end 0.98), which flatters the second runner (kvf16);
treat as an upper-bound-flavoured single pair, not a settled
magnitude. RSS delta **−458,740 KiB** vs KV-formula delta
460,544 KiB at cap 4112 (899.5 → 449.8 MiB) — exact within
allocator granularity. gen_sha identical both
(`d58d6e2e9553`). Direction agrees with s149/s163: at ctx4096
attention KV traffic is a large share, halved bytes help
prefill and do not hurt decode; magnitude needs the quiet
AB/BA rerun (round 2 was killed at the usage stop).

## Verdict

- **Memory: settled, exact.** RSS saving scales with ctx as
  the formula predicts: −229 MB at ctx2048, −459 MB at
  ctx4096 [VM t1]. This alone keeps default-on-long-ctx
  (adoption decision 2) defensible for memory-bound runs.
- **Speed at long ctx: direction positive, magnitude
  unproven.** ctx4096 single pair pp 1.221 / dec 1.149
  [VM t1 contended, load-fall flatters kvf16]; ctx2048 pp
  median 0.998 with ratios straddling 1.0. No regression
  signal at either ctx; no quotable win either.
- **Still owed:** quiet loadavg-gated AB/BA rerun at
  ctx4096 (≥2 rounds) + ctx2048, per QUEUE-BATCH2 #5;
  ctx8192 not attempted (f32 RSS ~2.3 GB + quadratic prefill
  under sibling memory pressure).

## Reproduce

```bash
# build both engines to /tmp/s231 (see bench.py header), then:
cd perf-longctx-kvf16
PP=2048 GEN=32 ROUNDS=3 python3 bench.py   # quiet machine
PP=4096 GEN=32 ROUNDS=2 python3 bench.py
```

Files: `bench.py` (paired harness + memory guard),
`bench_pp2048.txt`, `bench_pp4096.txt`, raw `run_*.txt`
(smoke + 4× ctx2048 + 2× ctx4096).

## s273 rerun attempt (2026-12-27) [VM t1] — memory-blocked

Combine binary both modes (`--kv f32` vs `--kv f16`,
`--load-threads 1`, via new `V17_EXTRA`/`KVF16_EXTRA` env
in `bench.py`), PP=4096 GEN=32 ROUNDS=2. CPU was quiet
(loadavg1 0.1-1.0) but MemAvailable stayed 0.2-1.23 GB,
below the memguard need 1.67 GB for ctx4096 f32; waited
~25 min, no run started, no numbers. Raw wait log
`bench_pp4096_s273.txt`. Quiet ctx4096 AB/BA still owed
when memory frees; s231 verdict unchanged.

## s290 rerun attempt (2026-12-27) [VM t1] — memory-blocked

Same ctx4096 gate as s273: MemAvailable sampled 0.42–1.14 GB
18:14–18:21Z, peak below the 1.67 GB memguard need and
falling, CPU quiet (loadavg1 ≤1.3). No run started, no
numbers; raw samples `bench_pp4096_s290.txt`. Quiet AB/BA
ctx4096 (≥2 rounds) still owed when memory frees.

## s328 rerun attempt — hypotheses (before run)

Same ctx4096 AB/BA gate as s273/s290 [VM t1], kvauto
binary both modes. H: MemAvailable likely still below
the 1.67 GB memguard need (513 MB at 19:06Z, sibling
lean waves running), so honest no-run with sampled
evidence; if memory frees above need, >=2 paired
rounds run and paired pp/dec ratios + RSS delta
(~-459 MB) are the claim. No numbers invented either way.

Result s328 [VM t1]: memory-blocked honest no-run.
MemAvailable sampled 0.39–1.40 GiB 19:11–19:17Z
(13 samples/30s, peak first sample then falling),
always below the 1.59 GiB memguard need; CPU quiet
(loadavg1 <=1.78). No run started, no numbers; raw
samples `bench_pp4096_s328.txt`. Hypothesis held.
Quiet AB/BA ctx4096 (>=2 rounds) still owed when
memory frees; s231 verdict unchanged.

## s336 rerun attempt — hypotheses (before run)

Same ctx4096 AB/BA gate as s273/s290/s328 [VM t1], kvauto
binary both modes, >=2 paired rounds if admitted.
H1: MemAvailable stays below the 1.59 GiB memguard need
(372 MB at 19:33Z, sibling lean waves running), so honest
no-run with sampled evidence, no numbers.
H2: if memory frees above need, paired f16/f32 pp/dec and
RSS delta (~-459 MB at ctx4096) are the claim; direction
unpredicted (s231 single round flattered f16).

Result s336 [VM t1]: memory-blocked honest no-run.
MemAvailable sampled 0.27-0.48 GiB 19:33-19:34Z
(6 samples/10s), always far below the 1.59 GiB memguard
need; CPU quiet (loadavg1 <=1.21). No run started, no
numbers; raw samples `bench_pp4096_s336.txt`.
Hypotheses checked: H1 held, H2 inconclusive (not
admitted). Quiet AB/BA ctx4096 (>=2 rounds) still owed
when memory frees; s231 verdict unchanged. Fourth
consecutive memory-blocked attempt (s273/s290/s328/s336):
schedule the rerun on an idle VM / Colab, not during
parallel lean waves.
