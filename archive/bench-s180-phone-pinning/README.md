# bench-s180-phone-pinning — big/little core pinning bench (s180)

Design + Termux-ready script only. No phone was available to this
lane, so **no [phone] number is claimed here**; the phone hypotheses
below are pre-registered for Jon's realme run and stay
`inconclusive (not run)` until that run exists. What is checked
tonight is the script itself [VM]: topology classification, affinity
probing, parsing, resume, paired-ratio summary.

Disjointness: s179 owns the Termux engine build + first realme
bench (this script takes that binary/model as inputs), s209 owns
the phone bench pack, s448 owns the NEON SDOT path. s180 touches
no engine source, no shipped engine, no kanban/STATUS/INDEX.

## Why pinning is not obviously a win on this SoC

Jon's realme 11 Pro+ 5G, Dimensity 7050: cpu0-5 = Cortex-A55
@2.0 GHz, cpu6-7 = Cortex-A78 @2.6 GHz (Jon's Termux output
2026-12-20; the script re-detects topology from sysfs and does not
trust this map blindly). Two facts fight each other:

1. **Placement**: unpinned, Android EAS may run pool workers on
   A55s or migrate them; pinning to the A78 pair should help
   compute-bound prefill.
2. **Straggler math**: the threaded engine partitions rows
   *equally* and statically (s136/s447 design) and barriers per
   dispatch. With equal shares, throughput in big-core units is
   `1 / max(share_big/1, share_little/r)` where `r` = little/big
   per-core rate. At r=0.55: big2 = 2.0, mix4 (2B+2L) = 2.2,
   lit4 = 2.2, mix6 (2B+4L) = 3.3, all8 = 4.4. So mix4 barely
   beats big2 on prefill despite 2x threads, and lit4 ≈ mix4 —
   the A78s finish their quarter and wait at the barrier. More
   threads help mainly by shrinking each little core's share.
   Decode is DRAM-bandwidth bound, so it should behave
   differently: known phone ggml Qwen3-0.6B Q4_K_M t4 pp512
   116.17 / tg128 24.54 tok/s, t2 decode −35% vs t4 (Jon's
   benches 2026-12-20/21) — thread count matters for decode
   bandwidth/latency parallelism even on little cores.

Process-level affinity (what an external script can do) sets the
mask for all workers; workers still float *within* the mask.
That is enough to test placement + straggler predictions, but
not weighted partitioning: giving big cores a bigger share only
works if each worker is pinned to a known core (per-worker
`sched_setaffinity` inside the engine), otherwise the big share
can land on an A55. The self-balancing alternative that needs
no per-worker pinning is over-decomposition: many small chunks
behind an atomic next-chunk counter, so fast cores simply take
more chunks. Which follow-up is worth building is exactly what
this bench decides (decision rules below).

## Arms

Engine arms (pp128/gen128, `--threads` = mask size,
`--load-threads 1`, `--prefill orig-drop --chunk 64` as in
s446; masks derived from detected topology, shown for the 7050):

| arm | threads | mask | question |
|---|---|---|---|
| big1 | 1 | {6} | per-core big rate |
| lit1 | 1 | {0} | per-core little rate → r |
| big2 | 2 | {6,7} | best homogeneous pair |
| unp2 | 2 | — | scheduler placement at t2 |
| mix4 | 4 | {0,1,6,7} | straggler test |
| unp4 | 4 | — | scheduler baseline (ggml t4 precedent) |
| lit4 | 4 | {0,1,2,3} | lit4 ≈ mix4 prediction |
| mix6 | 6 | {0,1,2,3,6,7} | share-shrink effect |
| all8 | 8 | {0..7} | everything pinned |

Optional ggml arms (`--llama-bench`, `-p 128 -n 128 -r 1 -ngl 0`,
`-t` = mask size): G_big2, G_unp4, G_mix4, G_all8 — same masks,
so E/G is per-mask, never cross-machine.

Protocol: 3 rounds default, arm order rotated by round
(position/thermal balance), paired per-round ratios are the
claim; absolutes labelled [phone tN mask]. Every run logs
loadavg, battery/thermal snapshot when readable, binary+model
sha256, wall time, rc. Results append to `results.jsonl`;
re-running skips completed (arm, round) pairs (resume after
thermal pause / Termux kill). Before any bench run, each mask
is probed: a child process is spawned with that affinity and
its `Cpus_allowed_list` read back. Android cpusets can clip
affinity (background app, power saver); if the honored mask ≠
requested mask the arm aborts loudly — a silently-unpinned arm
would poison every ratio. No `taskset` dependency (may not be
installed in Termux): affinity is set via `os.sched_setaffinity`
in `preexec_fn`, inherited by the engine's worker threads.

Phone time: 9 engine arms × 3 rounds = 27 runs (+12 ggml if
enabled). Per run ≈ model load/repack + 128/pp + 128/tg seconds;
at ggml-like phone rates that is ~10-20 s/run, ~5-9 min total,
but engine NEON speed is s179's unknown — run `--rounds 1`
first (~2-3 min) and read the script's per-run ETA heartbeat
before committing to 3 rounds. Keep the phone plugged in,
screen on, Termux foreground (cpuset), no other bench running;
let it cool between rounds if round-over-round decay (H7)
shows up.

## Hypotheses

Written before any s180 script test or phone run (Jon rule 12).
Phone predictions are [phone] = realme 7050, pp128/gen128,
paired per-round median ratios unless stated.

- H1 identity [phone, all arms]: engine gen_sha identical at
  every mask/thread count, 128 gen ids, rc=0. Why: pinning
  changes placement only; row partitions and per-row order are
  mask-independent (s447 H1 held [VM t1/t2/t4]).
- H2 per-core ratio [phone t1]: big1/lit1 pp 1.45-2.10,
  tg 1.10-1.40. Why: clock ratio 1.30 × A78 IPC/dotprod
  advantage on compute-bound prefill; decode is bandwidth-capped
  so the gap compresses. Measured r = lit1/big1 pp feeds the
  straggler model for H5 — if r lands outside 0.48-0.69 the
  H5 ranges must be recomputed from the model, not retro-fitted.
- H3 placement at t2 [phone paired]: big2/unp2 pp 1.00-1.25,
  tg 0.98-1.15. Why: EAS may already prefer A78s for a busy
  foreground process (then ≈1.00); any little-core placement or
  migration shows up mostly in prefill.
- H4 pinning at t4 [phone paired]: mix4/unp4 pp and tg both
  0.97-1.08. Why: at t4 the scheduler has little freedom to
  misplace (2B+2L is the natural set); pinning only removes
  migration. Adoption pass line: ≥1.03 paired median on pp or
  tg with no regression >1% on the other — below that, pinning
  is not worth engine complexity.
- H5 straggler signature [phone paired, pp]: mix4/big2
  0.95-1.20 (model at r=0.55: 1.10); lit4/mix4 0.90-1.10
  (model: 1.00 — the striking one); mix6/mix4 1.20-1.45
  (model 1.50, discounted for serial fraction); all8/mix6
  1.10-1.35 (model 1.33). Why: equal static partition +
  per-dispatch barrier; serial attention/quantize and
  min-bytes serial matvecs compress all ratios toward 1.
- H6 decode thread scaling [phone paired, tg]: mix4/big2
  1.10-1.35, all8/mix4 1.05-1.30. Why: decode gains from
  bandwidth/latency parallelism across cores (ggml phone t2
  decode −35% vs t4); straggler math binds less when the
  shared resource is DRAM, until bandwidth saturates.
- H7 thermal decay [phone]: median round3/round1 across arms
  pp 0.92-1.00. Why: 27 back-to-back runs heat a passively
  cooled phone; rotation keeps paired ratios usable, but
  decay <0.92 means absolutes are throttled and the protocol
  needs cooldowns or gen64.
- H8 ggml control [phone paired, if run]: G_mix4/G_unp4
  0.97-1.05 both metrics; G_all8/G_mix4 tg 0.95-1.15. Why:
  ggml threading + EAS already reach the t4 phone baseline
  (tg128 24.54); bandwidth saturates before 8 threads help
  decode. If ggml shows a big pinning gain and engine does
  not, the difference is partition/sync design, not placement.
- S1 affinity probe [VM]: child spawned with mask {0} and
  {1,3} reports exactly that `Cpus_allowed_list`; a mask the
  OS clips is detected and the arm refuses to run. Why:
  `sched_setaffinity` in preexec is inherited across exec;
  the probe is the only guard against Android cpuset clipping
  silently invalidating phone arms.
- S2 topology [VM]: synthetic 7050 sysfs fixture (max_freq
  2.0 GHz ×6, 2.6 GHz ×2) classifies big=[6,7], little=[0..5]
  and generates the 9 arms above; a homogeneous fixture
  degrades to a warning + unpinned-only arms, no crash. Why:
  max_freq tiers are the portable big/little signal in Termux
  (capacity may be unreadable); VM has one tier.
- S3 parser/resume/summary [VM]: synthetic engine + ggml
  outputs parse pp/tg/gen_sha exactly; a second invocation
  skips completed (arm,round) pairs; paired summary equals
  hand-computed ratios on fixture data. Why: resume is what
  makes a 27-run phone bench survivable (thermal pause,
  Termux kill) without redoing finished arms.
- S4 dry-run [VM]: `--dry-run` spawns no bench process and
  prints the full arm×round plan with masks and run count.

## Decision rules (what the phone run would change)

- H4 pass (mix4/unp4 ≥1.03): process-mask pinning is worth
  shipping as a launcher/engine flag (`--pin mix4|big|all`).
  H4 fail: skip pinning; scheduler placement is already fine.
- H5 held (straggler signature): equal static partition is
  the phone ceiling — next row is dynamic chunk queue
  (self-balancing, no per-worker pinning needed) or weighted
  partition + per-worker affinity; model upside at r=0.55 is
  mix4 2.2 → 3.1 big-units (+41% pp ceiling before serial
  fraction). H5 failed above (mix4 scales well): partition is
  not the binding constraint; look at bandwidth/serial next.
- H6 held + H5 held: thread count policy differs by phase —
  decode wants all8, prefill wants big2/mix6; a phase-aware
  `--threads-pp/--threads-tg` split is justified.
- H2 r near 1 (little ≈ big): heterogeneous design is moot on
  this SoC; treat as homogeneous 8-core and drop pinning work.

## Run on phone (after s179 provides binary + model)

Separate zsh file `run.zsh` (Jon's Termux convention; no /tmp,
no shebang execution). Edit the three paths at its top, then:

    zsh run.zsh            # dry-run plan + affinity probes
    zsh run.zsh go1        # 1 round smoke (~2-3 min est.)
    zsh run.zsh go         # 3 rounds, resumes finished arms

Send back `results.jsonl` + `summary.txt` from the output dir;
`## Hypotheses checked` for H1-H8 gets filled from those, and
only then is s180 done (rule 12).

## Files

- `pin_bench.py` — topology, arms, affinity probe, runner,
  parser, resume, paired summary. Stdlib only.
- `run.zsh` — phone wrapper (paths at top).
- `test_pin_bench.py` — [VM] tests for S1-S4.

## Hypotheses checked

Checked 2026-12-28 overnight [VM] for S1-S4 only (evidence:
`vm-test.log`, `test_pin_bench.py` 6/6 pass). H1-H8 need Jon's
realme and are **inconclusive (not run)** — no phone number is
claimed, and s180 is not done until the phone run fills them in
(rule 12). The script is ready for that run as-is.

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1-H8 | see above | not run (no device this lane) | inconclusive | phone run via run.zsh go1 -> go; decision rules above |
| S1 | probe honors {0},{1,3}; clipped mask refused | [VM] {0}->{0}, {1,3}->{1,3}; mask 0-7 on 4-vCPU VM honored as 0-3 -> detected, exit 3, no bench; invalid cpu999 -> None, no crash (bug found+fixed during check: preexec SubprocessError initially propagated) | held | probe gate stays mandatory before every phone bench |
| S2 | 7050 fixture -> big[6,7] little[0-5], 9+4 arms; homogeneous degrades | [VM] exact arm list/masks asserted; homogeneous -> unp1/2/4 only | held | if phone sysfs unreadable, script warns + --big/--little override path |
| S3 | parse/resume/summary exact | [VM] engine+ggml fixtures parse; fake-engine e2e 2 arms x 2 rounds pinned+unpinned, re-run "4 done, 0 to run", jsonl unchanged; paired fixture 1.1000 exact | held | resume trusted for thermal pause / Termux kill |
| S4 | dry-run spawns nothing, prints plan | [VM] 13 arms x 3 = 39 runs listed with masks, outdir not created | held | Jon sees full plan/time commitment before go |

Unverified on phone (only Jon's device can confirm): Termux
python `os.sched_setaffinity` + Android cpuset behavior,
cpufreq sysfs readability under SELinux, thermal/battery
readability, engine binary CLI from s179 matching the assumed
flags (`--ids/--gen/--prefill orig-drop/--chunk 64/
--load-threads/--threads`, s446 shape; `--extra-engine-args`
is the escape hatch), and actual per-run seconds (ETA
heartbeat reports it from run 1).
