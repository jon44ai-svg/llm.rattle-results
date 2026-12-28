# phone-s553-termux-build — s553 phone Termux build script prep

Prep only, disjoint: s179 owns the actual phone engine build+bench,
s554 pinning prep, s555 bench harness prep, s209 phone bench pack,
s280/s342 NEON pack (done). This dir touches no engine source, no
kanban/STATUS/INDEX, no other lane. **No [phone] number is claimed**;
the phone hypotheses stay `inconclusive (not run)` until Jon runs it
on the realme 11 Pro+ 5G (Dimensity 7050) in Termux.

## The blocker this script exists to surface in seconds

Shipped engine `engine-v19-kvauto` cannot build on the phone today,
for two independent reasons (both verified in-repo, not assumed):

1. **Compiler binary is x86-64.** Pinned Open Rattle `01736db1`
   `build/rattle` is an x86-64 ELF; it will not exec on aarch64
   Termux at all (`exec format error`).
2. **Codegen is x86-only.** `--processor` accepts only
   `x86-64-v3` (default) / `x86-64-v4+vbmi2+vnni+vpopcntdq`
   (`compiler/cli/src/arguments.rt:185,1094-1098`); no aarch64
   codegen, no NEON surface (`perf-neon/DESIGN.md`, s134). Even an
   aarch64-hosted rattle could not emit a phone binary today.

So a naive "copy build.sh to phone and run it" wastes a phone cycle
and fails cryptically. What *can* build+run on the phone today is
the NEON C oracle (`perf-neon/test_neon.c`, s280/s342 pack):
clang `-march=armv8.2-a+dotprod`, exact vs scalar oracle.

This prep therefore ships a **preflight-first** script:

- `preflight.py` (stdlib only) — detects arch, `asimddp`, RAM
  (`MemAvailable`), free disk, tools (clang/python3/git), model file
  (exact-case path, size, `GGUF` magic, case-insensitive candidates
  listed on miss), compiler ELF `e_machine` parsed directly (no
  `file` dependency: 62=x86-64, 183=aarch64), noexec-storage paths
  (`/sdcard`, `/storage`), and emits a verdict + `summary.json` +
  timestamped log under `~/s553-out/` (never `/tmp`, never shebang
  execution — Jon's Termux has neither).
- Verdicts: `READY_NEON_ONLY` (expected today: phone+clang+dotprod
  fine, engine blocked x86-only), `BLOCKED_ENGINE_X86_ONLY`,
  `READY_ENGINE_BUILD` (only if an aarch64 rattle binary is present
  AND the operator explicitly opts in — see below), `MISSING_INPUT`
  (model/compiler/clang absent or wrong), each with a distinct exit
  code so a wrapper/Jon can tell "blocked by upstream" from "you
  typo'd a path" from "ready".
- Modes: `plan` (print steps, spawn nothing, write nothing),
  `check` (preflight + summary.json), `neon` (build+run the NEON
  oracle, resume: skip if a prior result with the same source hash
  exists, `--force` to redo), `engine` (refuse fast with the
  blocker evidence unless verdict is `READY_ENGINE_BUILD` and
  `S553_ENGINE_GO=1`; then print — not silently run — the exact
  adapted build command, because that path is unverified on-device).
- One-run-at-a-time lock (`mkdir` lock dir under `~/s553-out/`),
  heartbeat line per step with elapsed seconds, memory warning when
  `MemAvailable` < 2 GiB or < 3x model size (repack copies; Android
  kills Termux whole on OOM).
- `run.zsh` — separate zsh wrapper, paths at top (Jon convention).

Phone time estimate: `check` <10 s; `neon` ~1 min (clang compile of
one C file + oracle run). No downloads, no `pkg install` performed
by the script — missing tools are reported with the exact package
name for Jon to approve/run himself.

## Hypotheses

Written before any s553 script test or phone run (Jon rule 12).
[VM] = this machine, script-logic tests; [phone] = realme 7050
Termux, pre-registered for Jon's run.

- H1 verdict today [phone]: `check` on the realme with the pinned
  x86-64 rattle copied over reports `BLOCKED_ENGINE_X86_ONLY` /
  `READY_NEON_ONLY` in <10 s, exit code distinct from
  `MISSING_INPUT`, and never attempts to exec the x86 binary. Why:
  ELF `e_machine` is read from bytes, not probed by execution.
- H2 NEON oracle [phone t1]: `neon` mode builds `test_neon.c` with
  Termux clang `-march=armv8.2-a+dotprod` and the oracle check
  passes exact (same S/M/T as [VM] emulation, s280). Why: `asimddp`
  confirmed on this SoC (Jon's Termux output 2026-12-20); the C
  reference is the spec a future port proves against. Any mismatch
  stops the phone lane — it would mean the oracle, not the phone,
  is wrong.
- H3 resume [phone]: re-running `neon` after a completed run skips
  the compile+run (hash match) and says so; `--force` redoes it.
  Why: Termux kills/thermal pauses must not redo finished work.
- H4 memory guard [phone]: with Qwen3-0.6B Q4_K_M (~0.4 GB) present,
  no OOM warning at idle `MemAvailable` (12 GB variant); warning
  fires iff `MemAvailable` < max(2 GiB, 3x model). Why: repack
  copies, not file size, set the budget.
- S1 ELF parser [VM]: synthetic headers classify 62->x86-64,
  183->aarch64; truncated/non-ELF/short files -> `unknown`, no
  crash. The real pinned `build/rattle` classifies x86-64.
- S2 verdict matrix [VM]: (aarch64 host + x86 compiler) ->
  BLOCKED_ENGINE_X86_ONLY; (aarch64 + aarch64 compiler, no opt-in)
  -> still not READY_ENGINE_BUILD; (+ `S553_ENGINE_GO=1`) ->
  READY_ENGINE_BUILD; missing model -> MISSING_INPUT with
  case-insensitive candidates listed; `/sdcard/...` model path ->
  noexec warning attached to any verdict.
- S3 plan purity [VM]: `plan` spawns no subprocess, creates no
  outdir/lock/log. Why: Jon sees the full commitment before `go`.
- S4 lock + summary [VM]: second concurrent run refuses via lock
  with the holder pid/time; `check` writes parseable
  `summary.json` containing verdict, arch, features, model,
  compiler machine, warnings — the file Jon sends back.
- S5 engine refusal [VM]: `engine` mode under BLOCKED verdict
  exits with the blocked code, prints both blocker reasons, and
  runs no build command. Why: fail in seconds, not after a
  multi-minute doomed compile.

## Run on phone (Jon, ~1 min)

Copy this dir + `perf-neon/test_neon.c` + `perf-neon/neon_kernel.h`
to `~/s553/` on the phone (Termux home, not `/sdcard`), edit the
paths at the top of `run.zsh`, then:

    zsh run.zsh          # plan only, spawns nothing
    zsh run.zsh check    # preflight, <10 s
    zsh run.zsh neon     # NEON oracle build+run, ~1 min, resumable

Send back `~/s553-out/summary.json` + the newest
`~/s553-out/preflight-*.log` (+ `neon-result.txt` if run). H1-H4
get checked from those; until then they are inconclusive and s553's
phone half is not done (rule 12). The engine build itself remains
s179, gated on upstream aarch64 codegen (UPSTREAM-ASKS #5).

## Files

- `preflight.py` — detection, verdicts, modes. Stdlib only.
- `run.zsh` — phone wrapper (paths at top).
- `test_preflight.py` — [VM] tests for S1-S5.
- `vm-test.log` — [VM] test evidence.

## Hypotheses checked

Checked 2026-12-28 overnight [VM] for S1-S5 + H3 logic only
(evidence: `vm-test.log`, `test_preflight.py` 20/20 pass; plus a
real [VM] `neon` run against `perf-neon/test_neon.c`: clang build
1.1 s, oracle `PASS: 2006 cases, 0 fails`). H1, H2, H4 need Jon's
realme and are **inconclusive (not run)** — no phone number is
claimed, and s553's phone half is not done until `run.zsh check` +
`neon` output comes back (rule 12).

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1/H2/H4 | see above | not run (no device this lane) | inconclusive | Jon: `zsh run.zsh check` then `neon`, send summary.json + log |
| H3 | resume skips on hash match | [VM] logic pass (fixture result+sha, "skipping (resume", rc0); phone rerun untested | held [VM logic] | `--force` / `neon-force` is the redo path |
| S1 | ELF 62/183 classify, junk unknown, real rattle x86-64 | [VM] all exact incl. real pinned `build/rattle` -> x86-64 | held | foreign binary never exec-probed |
| S2 | verdict matrix incl. candidates, noexec, memory | [VM] matrix exact; note stricter than written: on aarch64 the codegen block persists even with `S553_ENGINE_GO=1` (READY_ENGINE_BUILD only when host matches compiler AND no known codegen block) — opt-in cannot override a known impossibility; script needs a one-line update when upstream aarch64 codegen lands | held (stricter) | LFS-pointer model also -> MISSING_INPUT |
| S3 | plan spawns/writes nothing | [VM] rc0, outdir not created; `zsh -n run.zsh` OK | held | Jon sees commitment before go |
| S4 | lock refuses w/ holder; summary.json parseable | [VM] rc4 + holder pid shown; summary + preflight log written | held | send-back file is summary.json |
| S5 | engine refusal rc3, reasons, no build | [VM] rc3, both blockers + s179 pointer printed | held | fail in seconds, not a doomed compile |

Bug found+fixed during check: `platform.machine()` returns
`x86_64` while ELF parsing yields `x86-64`, so the [VM] check
initially reported a false arch mismatch; normalized in `gather()`
and re-verified (host=x86-64, compiler=x86-64, verdict reason now
the opt-in line). Memory warning also fired correctly on this VM
(MemAvailable ~1.1 GiB < 2 GiB budget).

Unverified on phone (only Jon's device can confirm): Termux clang
presence/version and `-march=armv8.2-a+dotprod` acceptance,
`/proc/cpuinfo` Features readability under Android/SELinux,
`MemAvailable` at idle, exact model filename on device, and H2
oracle exactness on real SDOT hardware.
