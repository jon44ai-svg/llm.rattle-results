# phone-s554-pinning-prep — s554 phone pinning script prep

Prep only, disjoint: s180 owns the engine pinning bench design +
script (`bench-s180-phone-pinning/`, done, phone run owed), s179
the phone engine build+bench, s553 Termux build preflight, s555
bench harness prep, s209 phone bench pack. This dir edits none of
those; it imports s180's topology/probe/parse helpers read-only.
**No [phone] number is claimed**; phone hypotheses stay
`inconclusive (not run)` until Jon runs it on the realme 11 Pro+ 5G
(Dimensity 7050: cpu0-5 A55 @2.0 GHz, cpu6-7 A78 @2.6 GHz).

## The gap this prep closes

s180's script cannot run on the phone today, for a reason found
after it landed: it requires `--engine-bin` + `--ids-file` even for
ggml-only arms, and per s553 the shipped engine cannot build on
aarch64 at all yet (x86-64 compiler binary, x86-only codegen). So
the pinning question — does mask pinning beat Android EAS
placement, what is r = little/big per-core rate, does the
straggler signature show — is currently unanswerable on-device
despite ggml `llama-bench` already running there (Jon's t4
pp512 116.17 / tg128 24.54 tok/s, 2026-12-20/21).

s554 prep = a **ggml-only pinning bench** that needs no engine
binary and no ids file, so Jon can answer H2/H4-analog/H5/H6/H8
(s180 numbering) in one short Termux session now, and the engine
arms reuse the same masks/verdicts later when s179 unblocks:

- All 9 s180 masks as ggml arms (G_big1, G_lit1, G_big2, G_unp2,
  G_mix4, G_unp4, G_lit4, G_mix6, G_all8), `-p 128 -n 128 -r 1
  -ngl 0`, `-t` = mask size, order rotated per round, paired
  per-round ratios are the claim. Default 3 rounds = 27 runs;
  `go1` = 1 round smoke first.
- **Belt-and-braces affinity**: s180's probed `preexec_fn`
  `sched_setaffinity` (probe gate mandatory, clipped mask aborts)
  PLUS ggml's native `-C/--cpu-mask <hex> --cpu-strict 1` when
  the binary's `--help` advertises it (verified present in ggml
  b13368 [VM]). Why both: inherited affinity constrains the
  process, but whether ggml's threadpool ever resets per-thread
  affinity is unverified; `--cpu-strict` is ggml's own contract.
  Feature-detected, never assumed: no `-C` in help -> preexec
  only + loud warning in every record.
- **Preflight in seconds** (s553 pattern): exact-case model path
  (+ case-insensitive candidates on miss), `GGUF` magic,
  llama-bench ELF `e_machine` vs host arch (never exec-probe a
  foreign binary), noexec-storage warning (`/sdcard`, `/storage`),
  `MemAvailable` warning < max(2 GiB, 3x model), one-run lock,
  topology detect with `--big/--little` override. Distinct exit
  codes: 2 usage/missing input, 3 affinity not honored,
  4 lock held / bench failure.
- **Resume keyed by fingerprint**, not just (arm, round): model
  size+sha256, llama-bench sha256, mask, threads, pp/tg sizes.
  s180's (arm, round) key would silently reuse results if Jon
  changed model/binary/mask between sessions — poisoned ratios.
  Changed fingerprint -> arm re-runs, old record kept in jsonl.
- **Decision summary**, not just ratios: measured r, straggler
  model predictions recomputed from measured r (not retro-fitted
  ranges), G_mix4/G_unp4 vs the s180 H4 adoption line (>=1.03
  paired median pp or tg, no regression >1% on the other),
  thermal decay round-last/round-first, and the resulting
  recommendation (ship `--pin` flag / skip pinning / dynamic
  chunk queue next) per s180 decision rules.
- Termux rules: stdlib only, no `/tmp`, no shebang execution,
  separate `run.zsh` with paths at top, heartbeat + ETA per run,
  results under `~/s554-out/` (`results.jsonl` + `summary.txt`
  are the send-back files), optional `--cooldown-s` between
  rounds, thermal/battery/loadavg snapshot per run when readable.

Phone time estimate: `plan`/`probe` seconds; `go1` 9 runs at
ggml phone rates (pp128 ~1-2 s + tg128 ~5 s + load) ~1-2 min;
`go` 27 runs ~4-6 min. Plugged in, screen on, Termux foreground
(cpuset), no parallel bench/build.

## Hypotheses

Written before any s554 script test or phone run (Jon rule 12).
[VM] = this machine, script-logic tests; [phone] = realme 7050
Termux ggml, pre-registered for Jon's run. Phone ranges inherit
s180 H2/H4/H5/H6/H8 where the arm set is identical, so the two
write-ups stay comparable; ggml partition/sync differs from the
engine's equal-static partition, which is itself a finding axis.

- H1 r per-core [phone t1 paired]: G_big1/G_lit1 pp 1.45-2.10,
  tg 1.10-1.40 (s180 H2). Why: clock 1.30x x A78 IPC/dotprod on
  compute-bound prefill; decode bandwidth-capped, gap compresses.
  Measured r feeds the straggler predictions in the summary.
- H2 pinning at t4 [phone paired]: G_mix4/G_unp4 pp and tg both
  0.97-1.05 (s180 H8). Adoption line >=1.03 on pp or tg with no
  regression >1% on the other. Why: EAS likely already places a
  busy foreground t4 process on 2B+2L; pinning only removes
  migration. Pass -> `--pin` worth shipping in engine launcher;
  fail -> scheduler placement is fine, drop pinning work.
- H3 placement at t2 [phone paired]: G_big2/G_unp2 pp 1.00-1.25,
  tg 0.98-1.15 (s180 H3). Why: at t2 EAS has real freedom to
  misplace onto A55s; any gain concentrates in prefill.
- H4 straggler signature, ggml [phone paired, pp]: G_mix4/G_big2
  and G_lit4/G_mix4 printed against model predictions from
  measured r (equal-static model at r=0.55: 1.10 and 1.00).
  Prediction: ggml beats the equal-static model on G_mix4/G_big2
  (>= model + 0.05) because ggml's threadpool work-steals /
  splits unevenly, unlike the engine's static partition. Why it
  matters: if ggml shows no straggler ceiling but s180 engine
  arms later do, the fix is partition design (dynamic chunks),
  not pinning. If ggml also hits the ceiling, pinning/weighted
  partition is the lever for both.
- H5 decode thread scaling [phone paired, tg]: G_mix4/G_big2
  1.10-1.35, G_all8/G_mix4 0.95-1.15 (s180 H6/H8). Why: decode
  gains from bandwidth/latency parallelism until DRAM saturates
  (ggml t2 decode was -35% vs t4 on this phone).
- H6 thermal decay [phone]: median last-round/first-round pp
  across arms 0.92-1.00 over 27 runs. Below 0.92: absolutes are
  throttled, protocol needs `--cooldown-s` / fewer gen tokens;
  paired ratios remain the claim either way (rotation).
- S1 mask conversion [VM]: cpu list -> ggml hex mask exact
  ({6,7}->0xc0, {0,1,6,7}->0xc3, {0..7}->0xff, {0}->0x1);
  unpinned arm emits no `-C`/`--cpu-strict` flags at all. Why:
  a wrong hex mask silently pins the wrong cores — the exact
  poison the probe gate exists to prevent, one layer down.
- S2 ggml-only gate [VM]: bench mode with only `--llama-bench`
  + `--model` (no engine-bin, no ids) runs; missing model /
  foreign-arch llama-bench / non-GGUF model each refuse in
  preflight with exit 2 and spawn no bench. Why: this is the
  whole point of s554 vs s180 — prove the engine requirement is
  gone and bad inputs still fail in seconds.
- S3 cpu-mask feature detect [VM]: fake llama-bench whose
  `--help` lacks `-C` -> commands carry no `-C`, records carry
  `cpu_mask_native=false` + warning; help with `-C` -> pinned
  arms carry `-C <hex> --cpu-strict 1`. Real b13368 `--help`
  contains `-C, --cpu-mask`. Why: Jon's phone ggml build/version
  is unknown; assuming the flag risks a failed phone cycle.
- S4 resume fingerprint [VM]: completed (arm, round) with same
  fingerprint is skipped; same (arm, round) with changed mask or
  model sha re-runs. Why: s180's key alone poisons ratios across
  sessions.
- S5 decision summary [VM]: fixture results with known ratios
  produce exact r, model predictions from that r, H2 verdict
  (pass/fail vs 1.03 line incl. >1% regression veto), and
  thermal decay. Why: Jon should not hand-compute the verdict
  from summary.txt on the phone.
- S6 plan purity + lock [VM]: `plan` spawns no bench, creates
  no outdir/lock; second concurrent run refuses via lock with
  holder info. Why: s553 pattern — see commitment before `go`,
  never two benches heating the phone at once.
- S7 real ggml smoke [VM t2]: one real b13368 `llama-bench`
  run through the script (pp32/n32, mask {0,1}, `-C 0x3
  --cpu-strict 1`, Qwen3-0.6B Q4_K_M) parses pp/tg > 0, rc=0.
  Labelled [VM], no phone claim. Why: proves flag syntax +
  parser against the real binary, not only fixtures, before
  Jon spends a phone cycle.

## Run on phone (Jon, ~2 min smoke)

Copy this dir AND `bench-s180-phone-pinning/` (imported helpers)
to `~/` on the phone (Termux home, not `/sdcard`), edit the
paths at the top of `run.zsh`, then:

    zsh run.zsh          # plan only, spawns nothing
    zsh run.zsh probe    # preflight + affinity probes only
    zsh run.zsh go1      # 1 round, 9 ggml arms, ~1-2 min est.
    zsh run.zsh go       # 3 rounds, resumes finished arms

Send back `~/s554-out/results.jsonl` + `~/s554-out/summary.txt`.
H1-H6 get checked from those; until then they are inconclusive
and s554's phone half is not done (rule 12).

## Files

- `pin_prep.py` — preflight, ggml-only arms, runner, decision
  summary. Stdlib only; imports s180 helpers read-only.
- `run.zsh` — phone wrapper (paths at top).
- `test_pin_prep.py` — [VM] tests for S1-S6 (+S7 manual smoke).
- `vm-test.log` — [VM] test evidence.

## Hypotheses checked

Checked 2026-12-28 overnight [VM] for S1-S7 only (evidence:
`vm-test.log`, `test_pin_prep.py` 6/6 pass, real b13368 smoke).
H1-H6 need Jon's realme and are **inconclusive (not run)** — no
phone number is claimed, and s554's phone half is not done until
the phone run fills them in (rule 12). The script is ready for
that run as-is: `zsh run.zsh probe` then `go1` then `go`.

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1-H6 | see above | not run (no device this lane) | inconclusive | phone run via run.zsh; decision block in summary.txt |
| S1 | hex masks exact; unpinned emits no -C | [VM] 0xc0/0xc3/0xff/0x1 exact; unpinned + native-off both flag-free | held | mask conversion trusted |
| S2 | ggml-only runs; bad inputs refuse exit 2, no bench | [VM] fake-bench e2e rc0 pp/tg parsed; missing model, non-GGUF, foreign-arch ELF all exit 2, no results file | held | engine/ids requirement proven gone; fail-in-seconds |
| S3 | -C feature-detected from --help | [VM] help-with -> `-C <hex> --cpu-strict 1` + cpu_mask_native=true; help-without -> no flags + false; real b13368 help has `-C, --cpu-mask` | held | unknown phone ggml version safe either way |
| S4 | resume skips same fingerprint, re-runs changed | [VM] re-run adds 0 records; model appended -> arms re-run, old records kept | held | cross-session ratio poisoning closed |
| S5 | decision summary exact on fixtures | [VM] r=0.5500, model mix4/big2=1.1000 lit4/mix4=1.0000 exact, H2 PASS at pp1.10/tg1.00, FAIL under tg regression veto, decay 0.5000 exact | held | verdict readable on-phone, no hand math |
| S6 | plan pure; lock refuses | [VM] dry-run rc0, outdir not created; held lock -> exit 4 with holder, no results | held | commitment visible before go |
| S7 | real b13368 smoke parses, rc0 | [VM t2 contended loadavg ~3] pp32/tg32 mask {0,1} `-C 0x3 --cpu-strict 1`, rc0, pp=79.02 tg=17.83 parsed (absolutes steal-affected, not a claim) | held | flag syntax + parser proven vs real binary |

Notes: MemAvailable warning fired correctly on this VM (0.2-0.9
GiB free during tests < 2 GiB budget) — warning only, bench still
ran; on the 12 GB phone it should stay silent at idle (s553 H4
analog, unverified). No bug found during check beyond that.

Unverified on phone (only Jon's device can confirm): Termux
python `os.sched_setaffinity` + Android cpuset behavior, whether
Jon's phone llama-bench build advertises `-C/--cpu-mask` (script
falls back loudly if not), cpufreq sysfs readability under
SELinux (`--big/--little` override in run.zsh), exact
llama-bench/model paths on device, thermal/battery readability,
and actual per-run seconds (ETA heartbeat reports it from run 1).
