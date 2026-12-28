# phone-s555-bench-harness — s555 phone bench harness prep

Prep only, disjoint: s553 owns Termux build preflight, s554/s180 own
core pinning, s179 owns the actual phone engine build+first bench,
s209 owns the phone bench pack. This dir touches no engine source,
no kanban/STATUS/INDEX, no other lane. **No [phone] number is
claimed**; phone hypotheses stay `inconclusive (not run)` until Jon
runs it on the realme 11 Pro+ 5G (Dimensity 7050, 12 GB) in Termux.

## What this is for

The day an aarch64 engine binary exists (s179, gated on upstream
aarch64 codegen — s553), the first phone question is the north-star
one: engine vs ggml, same phone, same model, same threads, paired.
`bench-fair6/run.py` answers it on [VM t1] but is unusable on the
phone: hard-coded VM paths, `taskset -c 3`, no resume, no lock, no
thermal/battery state, no noise floor, one thread count, and it
would happily exec-probe an x86-64 binary. s180's harness is
pinning-shaped (9 mask arms). s555 is the general fair harness:

- Arms: engine `E_t{1,2,4}` vs ggml `G_t{1,2,4}` (`llama-bench
  -p 128 -n 128 -r 1 -ngl 0` — CPU only; Mali Vulkan was closed
  2026-12-20/21, `-ngl 0` is mandatory, never a GPU arm), pp128
  (`ids_pp128.txt`, the bench-fair6 prompt) + gen128,
  `--prefill orig-drop --chunk 64 --load-threads 1` (fair6 shape).
  Unpinned on purpose: placement/masks are s554/s180's question;
  this harness must not confound the first E/G ratio with pinning.
- Protocol: identity gate first (Paris verify + gen_sha; a wrong-
  numerics binary never gets a speed number), then rounds with arm
  order rotated per round (thermal/position balance), paired
  per-round E/G ratios are the claim, absolutes labelled
  `[phone tN]`, never compared to [VM]/[Colab] numbers.
- A/A noise floor: engine t4 repeated as its own arm pair in the
  rotation (`E_t4` vs `E_t4b` are the same binary/flags) so the
  phone's own spread is measured in-session; an E/G gap smaller
  than the A/A spread is reported as `within-noise`, not a win.
- Phone guards bench-fair6 lacks: refuse x86-64 ELF engine/ggml
  (read `e_machine`, never exec-probe), refuse `/sdcard`/`/storage`
  paths (noexec), warn/refuse on low `MemAvailable`
  (< max(2 GiB, 3x model) — repack copies, Android OOM-kills
  Termux whole), battery/thermal snapshot per run when readable,
  optional cooldown sleep between rounds, one-run lock, heartbeat
  + ETA per run, resume (skip completed (arm,round); identity
  mismatch on resume refuses rather than mixing binaries), all
  output under `~/s555-out/` — never `/tmp`, never shebang exec
  (Jon's Termux has neither).
- Modes: `plan` (print arms/rounds/run-count/time estimate, spawn
  nothing, write nothing), `verify` (Paris + gen_sha only),
  `go` (full paired bench), `summary` (re-summarize existing
  `results.jsonl` without running anything).
- Send-back: `results.jsonl` + `summary.txt` + `meta.json`
  (binary/model sha256, arch, features, battery/thermal start).

Phone time estimate: verify ~30 s; go 3 rounds x 7 arms = 21 runs,
per run load/repack + 128/pp + 128/tg s; at Jon's ggml phone rates
(t4 pp512 116.17 / tg128 24.54, 2026-12-20/21) ggml runs ~7 s,
engine unknown until s179 — plan prints the count and the first
round's measured wall times set the ETA heartbeat. Run
`--rounds 1` first. Plugged in, screen on, Termux foreground, no
parallel build/bench (a build during a bench invalidates numbers).

## Hypotheses

Written before any s555 script test or phone run (Jon rule 12).
[VM] = this machine, script-logic tests with fake binaries;
[phone] = realme 7050 Termux, pre-registered for Jon's run.
Phone speed ranges are deliberately wide: no aarch64 engine exists
yet, so these are sanity bands that catch a broken harness/port,
not performance promises.

- H1 identity [phone, all engine arms]: gen_sha identical across
  t1/t2/t4 and all rounds, gen_n=128, Paris verify contains
  "Paris", rc=0. Why: thread count changes partitioning, not
  per-row order (s447 H1 held [VM]); a sha split means a numerics
  bug in the port and every speed number is void.
- H2 ggml control [phone t4]: G_t4 pp128 90-140 tok/s, tg128
  20-30 tok/s. Why: Jon's ggml t4 pp512 116.17 / tg128 24.54
  (2026-12-20/21); pp128 differs from pp512 (shorter prompt, less
  amortisation) so the band is wider downward. Outside band =
  wrong binary/backend/threads (e.g. Vulkan left on, `-ngl`
  missing), not a discovery.
- H3 thread scaling [phone paired, ggml]: G_t4/G_t1 tg 1.8-3.2,
  G_t2/G_t1 tg 1.3-2.0; pp scaling larger than tg at each step.
  Why: decode is DRAM-bandwidth bound (ggml t2 decode -35% vs t4
  on this phone), prefill is compute bound and scales further.
- H4 engine sanity [phone t4]: E_t4 pp128 >= 20 tok/s and tg128
  >= 8 tok/s, i.e. within ~6x/3x of ggml. Why: [VM t1] engine is
  0.54x/0.77x ggml (bench-fair6 paired); a first NEON port losing
  more than another ~3-10x vs that ratio signals scalar fallback /
  missing dotprod, which the harness must surface, not average
  away. This is a broken-port detector, not the north-star gate.
- H5 A/A noise floor [phone paired]: E_t4/E_t4b median pp and tg
  within 0.97-1.03, per-round ratios within 0.92-1.08. Why: same
  binary/flags interleaved; spread beyond that is thermal/
  scheduler noise and sets the minimum claimable E/G gap.
- H6 thermal decay [phone]: median round3/round1 across arms
  pp 0.90-1.00 at 3 rounds no cooldown. Why: 21 back-to-back runs
  heat a passively cooled phone (s180 H7 same shape); decay
  <0.90 means absolutes are throttled, paired ratios only, and
  the protocol needs `--cooldown` or gen64.
- S1 parsers [VM]: real bench-fair6 engine + ggml run files parse
  pp/tg/gen_sha/gen_n exactly (60.83/30.55, sha 6f9867799d6f,
  n=128; ggml 119.43/39.50); truncated/garbage output -> None
  fields, no crash, run marked failed not zero.
- S2 plan purity [VM]: `plan` spawns no subprocess, creates no
  outdir/lock/results, prints 7 arms, run count = arms x rounds,
  and the `-ngl 0` ggml shape. Why: Jon sees the full phone-time
  commitment before `go`.
- S3 guards [VM]: x86-64 ELF engine on an aarch64-claimed host ->
  refuse before any spawn with the s553 blocker pointer;
  `/sdcard/...` model path -> refuse; MemAvailable below budget
  -> refuse with numbers; missing ids file / ids != 128 -> refuse.
  Each refusal has a distinct exit code.
- S4 resume + identity [VM]: fake-binary e2e 2 rounds completes,
  re-run skips all (arm,round) pairs and results.jsonl is
  unchanged; changing the engine binary sha between runs refuses
  resume (no mixing binaries in one results file); a failed arm
  (rc!=0 or unparseable) stops the bench and is not recorded as
  done, so fixing + re-running resumes at that arm.
- S5 summary math [VM]: paired E/G medians, A/A spread, and
  `within-noise` verdict equal hand-computed values on fixture
  results; summary labels every number `[phone tN]`-shaped (label
  is a parameter, [VM] in tests) and never emits a cross-machine
  comparison.
- S6 lock [VM]: second concurrent `go` refuses via lock with
  holder pid/time; lock released on clean exit and on failure.

## Run on phone (Jon, after s179 provides an aarch64 engine)

Copy this dir + `ids_pp128.txt` to `~/s555/` on the phone (Termux
home, not `/sdcard`), edit paths at the top of `run.zsh`, then:

    zsh run.zsh            # plan only, spawns nothing
    zsh run.zsh verify     # Paris + gen_sha gate, ~30 s
    zsh run.zsh go1        # 1 round smoke, read ETA heartbeat
    zsh run.zsh go         # 3 rounds, resumes finished arms

Send back `~/s555-out/results.jsonl` + `summary.txt` + `meta.json`.
H1-H6 get checked from those; until then they are inconclusive and
s555's phone half is not done (rule 12).

## Files

- `bench_harness.py` — arms, guards, runner, parsers, resume,
  paired summary. Stdlib only.
- `run.zsh` — phone wrapper (paths at top).
- `test_bench_harness.py` — [VM] tests for S1-S6.
- `vm-test.log` — [VM] test evidence.

## Hypotheses checked

Checked 2026-12-28 overnight [VM] for S1-S6 only (evidence:
`vm-test.log`, `test_bench_harness.py` 32/32 pass; `zsh -n run.zsh`
OK; a real `plan` run prints 7 arms / 21 runs / rotation and the
would-refuse guard for a missing engine). H1-H6 need Jon's realme
plus an aarch64 engine (s179) and are **inconclusive (not run)** —
no phone number is claimed, and s555's phone half is not done until
`run.zsh verify` + `go1`/`go` output comes back (rule 12).

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1-H6 | see above | not run (no device / no aarch64 engine this lane) | inconclusive | Jon: after s179, `zsh run.zsh` -> `verify` -> `go1` -> `go`, send results.jsonl+summary.txt+meta.json |
| S1 | fair6 files parse exact; junk -> None | [VM] engine 60.83/30.55 sha 6f9867799d6f n=128 hwm 873000; ggml 119.43/39.50 build 7b923e60a (13368); junk None, no crash | held | parsers trusted against real engine/ggml shapes |
| S2 | plan spawns/writes nothing, 7 arms, -ngl 0 | [VM] rc0, arms=7 runs=21, outdir not created | held | Jon sees phone-time commitment before go |
| S3 | guards refuse w/ distinct codes pre-spawn | [VM] x86 ELF on aarch64 rc3, /sdcard rc5, low MemAvailable rc6, ids!=128 rc2; nothing written | held | foreign binary never exec-probed; script wrappers warn (arch unverified) |
| S4 | resume skips; changed binary refuses; failed arm stops unrecorded | [VM] fake e2e 15 rows (verify+14), re-run 0/14 + jsonl unchanged, changed engine rc7, failing arm rc8 with only verify recorded | held | thermal pause / Termux kill / fix-and-resume safe; no mixing binaries |
| S5 | paired/A-A/within-noise/thermal math exact | [VM] E/G median 0.5119, A/A spread 0.0196, both verdicts, thermal line, summary mode | held | claimable-gap rule is mechanical, not eyeballed |
| S6 | lock refuses w/ holder; released after | [VM] second acquire rc4 + holder, release clean | held | one bench at a time on the phone |

Unverified on phone (only Jon's device can confirm): engine CLI
flags from s179 matching the assumed shape (`--ids/--gen/--prefill
orig-drop/--chunk 64/--load-threads/--threads`, fair6/s180 shape;
`--extra-engine-args` is the escape hatch), Termux
`termux-battery-status` + thermal sysfs readability, MemAvailable
at idle vs the 2 GiB/3x-model budget, llama-bench path/flags on
device, and actual per-run seconds (ETA heartbeat reports it from
run 1). H4's sanity band is a broken-port detector only; the
north-star E/G claim needs H5's A/A floor from the same session.
