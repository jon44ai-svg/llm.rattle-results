# s592 — false-sharing argmax fix (FS-11) [VM t1/t2]

W-next 6/6, branch quill/kl-verify. No promotion.
Prior: s140 audit FS-1..FS-10; s491 delta audit found FS-11:
`argmax_slots: [AtomicU64; 8]` in archived candidate
`archive/engine-v19-kvauto-threaded` — all workers' kind-9
result slots in one 64 B span (source offset 264..328),
sharing the descriptor `chunk` line; n stores/token, bound
<=~0.4 us/token at t4, <0.01% of step. Shipped v20 has no
thread pool, so the fix lands in a candidate copy here
(transform from the archived candidate, anchor-asserted;
archived dir untouched), ready for pool integration
(lane 05 P5-02). Fix: pad each slot to its own 64 B span
(`[[AtomicU64; 8]; 8]`) + 7-u64 pad before the array so
slot 0 starts on a source-order 64 B boundary (320) clear
of `chunk`. No other pool change.

## Hypotheses

Written before any s592 run (CLAUDE rule 12). VM contended
by sibling W-next workers: paired AB/BA interleaved only,
absolutes unquotable, loadavg recorded, files+tail logs.

- H1 (exactness): patched and unpatched candidate both
  gen_sha `6f9867799d6f` pp128/gen128 at `--threads 1`
  and `--threads 2` [VM]. Why: slot layout cannot change
  the reduce (same packed values, ascending-worker order,
  tie-break unchanged).
- H2 (false-sharing effect, decode t2): paired patched/
  unpatched decode ratio median in [0.99, 1.03] [VM t2,
  taskset 0-3, pp128/gen128, AB/BA]. Why: s491 bound
  <0.01%/token; lane05 P5-02 predicts +0.00-0.03 on
  t2/t1. A median >1.05 = noise/other cause, profile
  before claiming; <0.99 = padding hurt (layout shift),
  investigate before integration.
- H3 (t1 no-op): paired t1 decode ratio median in
  [0.99, 1.01] — kind-9 serial path stores slot 0 only,
  no sharing exists at t1. Serves as A/A noise gauge for
  H2 under contention.
- H4 (static): audit script confirms source-order slot
  offsets 320,384,...,768 (each own 64 B line at any
  64 B-aligned base; repr(Rust) caveat stated, FS-1),
  and no other per-worker shared write introduced.
- Gate: H1+H4 must pass to call the fix landed-in-
  candidate; H2/H3 are measurement, a null result is the
  predicted success (fix is integration hygiene, not a
  speed claim). No t4 claim on this VM (quota).

## Results [VM t1/t2] 2026-12-28 (bench.log, bench2.log, audit.py)

Both builds 893,496 B, 1 simplify note (as archived base).
gen_sha `6f9867799d6f` pp128/gen128 patched AND unpatched
at t1 and t2, every run (16/16 + 16/16). Audit PASS:
slots at source-order 320,384,...,768, each own 64 B line.
Paired AB/BA decode ratios, two sessions (loadavg 0.7-4.3,
quota steal bursts; absolutes unquotable):
- t2 session1 median 0.949 [0.856-1.001], session2 1.004
  [0.654-1.287]; pooled 8 rounds median **0.994**.
- t1 session1 median 1.002 [0.861-1.080], session2 1.092
  [1.001-1.174]; pooled median 1.068 — t1 A/A noise gauge
  itself is +-10%, so no sub-3% effect is resolvable here.
Verdict: fix landed in candidate, exact, static-clean;
speed effect null within noise as predicted (s491 bound
<0.01%/token) — integration hygiene for pool landing
(P5-01/P5-02), not a speed claim. repr(Rust) reorder
caveat (FS-1) remains for integration: add repr(C,align(64))
or CachePadded when pool ships, repoint
tools/check_threadpool_audit.py at shipped pool (s491 H5).

## Hypotheses checked

| # | predicted | measured [VM] | verdict | what it changes |
|---|---|---|---|---|
| H1 | gen_sha pin both, t1+t2 | 32/32 runs `6f9867799d6f` | held | fix is layout-only |
| H2 | t2 paired median [0.99,1.03] | pooled 0.994 (sessions 0.949/1.004) | held pooled, noisy | null effect confirmed within noise |
| H3 | t1 median [0.99,1.01] | pooled 1.068, range 0.861-1.174 | failed (noise gauge) | VM steal >> FS effect; no t1 claim either way |
| H4 | slots own lines, no new sharing | audit PASS 320..768 step 64 | held | ready for pool integration |
| Gate | H1+H4 | pass | fix landed-in-candidate | integration row owns repr/align + audit repoint |
