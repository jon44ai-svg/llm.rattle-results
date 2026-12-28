# perf-tu-multiacc-s676 — multi-accumulator TU matvec micro (P2-05)

Wave2 worker C, s676. Micro only: no engine change, no promotion,
no downloads. Foreign-C VNNI TU form is UNPROVED (Jon-approved
surface, shipped `engine-v20-vnni`); this dir reimplements the
current decode TU inner form standalone (`vnni_decode.c`
`matvec512`: lane=row16, per-j single `acc` dpbusd chain of
C=8 chunks Q4 / C=4 Q6, serial S/M mullo-add per j, ab-broadcast
prep + bsum recompute included identically in every arm) and
prices multi-accumulator variants against it, bitwise-exact.

Variants (integer S/M addition is associative; f32 epilogue
association/order per block unchanged, so bitwise identity is
the exactness gate, plus a scalar oracle on a small shape):
- `base`  current TU form, single acc chain per j.
- `acc2`  chunk chain split into 2 independent accs per j.
- `acc4`  chunk chain split into 4 independent accs per j
  (Q6 C=4: one chunk per acc).
- `jpar2` 2 j-groups interleaved, partial S/M per group.
- `jpar4` 4 j-groups interleaved, partial S/M per group.
- `g2`    2 row-groups (g16) interleaved, base inner form.

Shapes (Qwen3-0.6B classes): Q4 q 2048x1024, Q4 gate
3072x1024, Q6 down 1024x3072, Q6 head shard 32768x1024
(streaming; full head 151936x1024 priced by shard scaling in
the aggregate). Aggregate = decode-token-weighted sum
(q/k/o/gate/up Q4 x28, v/down Q6 x28, head x1, using measured
per-shape times; k/o/v proxied by q/down shapes as labelled).

Method: serial benches only, `taskset -c 3` [VM t1], paired
interleaved AB/BA per variant vs base in one process, load
gate: wait for loadavg1m < 2 (bounded), else run labelled
paired-only/contended and absolutes are unquotable. Files+tail:
`run2.log`-`run5.log`, `results.json`. Amendment after session1
(block timing, A/A median 1.83 under steal epochs, kept as
`run1-blocktiming-inconclusive.log`): timing is per-rep paired
AB/BA, median of per-pair ratios (201 pairs/shape, 100 head
shard), p25/p75 reported. `g4` (4 row-groups interleaved) was
added exploratory after g2 signal in sessions 2-3; it is not
in the pre-registered hypotheses and is labelled as such.

## Hypotheses

Written before any build/run in this dir (CLAUDE rule 12).
Lane02 P2-05 prior: micro time 0.88-0.96 Q4 / 0.92-1.00 Q6
[VM t1]; s285 counter-prior: 4-acc maddubs c4/c1 0.86-1.04
[GH Actions t1], single acc saturates there.

- H676a exactness [VM t1]: every variant bitwise identical to
  `base` on every shape (memcmp bad=0), and base bitwise vs
  scalar oracle on the small shape. Why: integer reassociation
  only; f32 epilogue untouched.
- H676b Q4 paired speed (base/variant time) [VM t1]: best of
  acc2/acc4/jpar2/jpar4/g2 on gate+q shapes 1.00-1.10, median
  variant 0.98-1.05. Why: vpdpbusd latency ~5cyc vs throughput
  1-2cyc leaves chain stalls only where loads keep up (resident
  2-3MB weights); ab/w load ports cap the gain.
- H676c Q6 paired speed [VM t1]: best variant 0.98-1.06 on
  down, 0.97-1.03 on head shard. Why: shorter chain (C=4),
  epilogue-heavier; head is DRAM-streaming so ILP cannot help.
- H676d aggregate decode-token-weighted paired speed [VM t1]:
  best variant 0.99-1.07. Gate (lane02 P2-05): >=1.05 paired
  exact to propose engine integration; honest kill if <1.02
  (record form-specific null, cf s285); 1.02-1.05 = park,
  quiet/Actions confirm owed before any engine row.
- H676e A/A control [VM t1]: base-vs-base paired median
  0.99-1.01; if outside, all ratios that session are
  inconclusive beyond the A/A spread.

## Hypotheses checked

Sessions 2-5 [VM t1, EPYC 9D64, loadavg1m 1.0-2.2 at start,
paired-only, absolutes unquotable]. Exactness bad=0 every
session (oracle Q4/Q6 + bitwise all variants/shapes).

- H676a exactness: HELD. bad=0 in run2-run5.
- H676b Q4 best 1.00-1.10: FAILED low for acc/jpar forms
  (acc2 0.95-0.97, acc4 0.90-0.93, jpar2 0.95-0.99, jpar4
  0.93-0.96 across q/gate, sessions 2-5); g2 0.97-1.12
  (gate unstable by cache epoch), exploratory g4 1.12-1.19.
  Chain latency is not binding; extra acc/S/M registers and
  combine ops cost. The binding resource is load ports:
  base loads w+ab (2x64B) per dpbusd, g-interleave shares
  the ab load across row-groups.
- H676c Q6 best 0.98-1.06 down / 0.97-1.03 head: FAILED high
  on down (g2 1.26-1.29 all sessions, g4 1.44); head shard
  inconclusive (steal-bimodal pairs, p25~0.15/p75~7, median
  g4 1.15-1.35, A/A median 0.85-1.21). Q6 shorter chain +
  ab-share helps most where cols=3072.
- H676d aggregate best 0.99-1.07, gate >=1.05, kill <1.02:
  acc2/acc4/jpar2/jpar4 aggregate excl-head 0.92-0.99 in
  sessions 4-5 => KILL those forms (<1.02, form-specific
  null, cf s285). g2 aggregate excl-head 1.062/1.079
  (sessions 4-5; 1.068 session3) => passes >=1.05 gate.
  Exploratory g4 aggregate excl-head 1.201/1.236, incl-head
  1.274/1.191 => passes gate by a wide margin; needs its
  own pre-registered confirm (quiet + Actions Xeon/EPYC)
  before engine integration, per exploratory label.
- H676e A/A 0.99-1.01: HELD excl-head (aggregate A/A
  0.999-1.002 sessions 3-5); FAILED session1 block timing
  (1.83) which is why per-rep pairing replaced it; head
  shard A/A outside range => head ratios inconclusive.

Verdict s676: multi-accumulator within-j forms DEAD
(acc2/acc4/jpar2/jpar4 all <1.02 paired exact). Row-group
interleave is the live form: g2 >=1.05 gate pass, g4
exploratory ~1.20-1.24 excl-head. Next row (not this micro):
pre-registered g4 (and g4+broadcast-acts P2-06a, which also
removes the ab load) confirm quiet/Actions, then engine
candidate decode TU g4 with gen_sha identity; rows must be
multiple of 64 for g4 (all Qwen3-0.6B shapes are), tail
fallback to base/g2. No engine change in this row.
