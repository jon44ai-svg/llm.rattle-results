# s97 — Runtime keep-alive / idle-timeout procedure

Status: procedure + dry-run simulator only. Nothing here connects to
Colab, reads credentials, or keeps a runtime alive. Live use is a
separate, explicitly authorised session.

## Hypotheses

Written before the simulator was implemented or run (CLAUDE.md
rule 12). All checks are local dry-runs on this VM; no Colab
connection, no `google.com` subdomain, no credentials.

- H1 (schedule): with check interval
  `clamp(idle_timeout / 6, 1, 15)` minutes, a simulated run gets at
  least 3 scheduled checks strictly before the idle deadline
  (`last_activity + idle_timeout`) for idle timeouts of 30, 60 and
  90 minutes — so one missed check still leaves a checkpoint
  warning. Why: interval <= idle/6 by construction, capped at 15.
- H2 (host fence): the endpoint validator accepts only `https`
  hosts ending in `.prod.r.colab.dev` or `.googleapis.com`, and
  rejects every `google.com` host, lookalikes
  (`x.prod.r.colab.dev.evil.example`, `evilprod.r.colab.dev` — no
  dot boundary before `prod`), userinfo URLs, and plain `http`.
  Why: suffix check with a dot
  boundary plus scheme/userinfo checks (Jon's rule 9).
- H3 (dry-run purity): the script imports no network module
  (`socket`, `urllib`, `requests`, `http.client`), reads no
  environment variables, and `--live` is refused with a non-zero
  exit. Why: it is a planner/simulator by construction, verified
  by static scan + running it, not by trust.
- H4 (checkpoint before reclaim): in a simulated all-failure run,
  the planner emits `CHECKPOINT_AND_STOP` no later than
  `idle_deadline - checkpoint_lead`, and never schedules a check
  past the hard `max_runtime` cap in any simulation. Why: the
  checkpoint decision is deadline-driven, not failure-count-driven
  alone, and max-runtime is a hard stop.
- H5 (determinism): identical inputs produce byte-identical
  timelines across two runs (seeded jitter, default jitter 0).
  Why: no wall clock or unseeded randomness in the planner.

## Procedure

Goal: a long job the operator started finishes, or its state is
checkpointed before an idle reclaim — never fabricated activity
(no auto-clickers, busy loops, or fake pings to evade an idle
policy; if real work stops progressing, checkpoint and stop).

### Before starting the job

1. Pick the budgets up front and write them in the run log:
   assumed idle timeout (an input, not a claimed Colab constant —
   it varies by tier/policy), hard max-runtime cap, checkpoint
   lead (default 10 min). Dry-run the schedule first:
   `python3 keepalive.py --dry-run --idle-timeout-min 90
   --max-runtime-min 720 --simulate ok` and the `--simulate fail`
   variant; confirm the checkpoint point lands before the idle
   deadline in the failure timeline.
2. Make the job resumable before it is long: checkpoint state
   (inputs, progress, hashes of artifacts) to durable storage at
   every check interval or better, with a resume entry point that
   skips completed work. A keep-alive plan without a checkpoint
   is just a slower way to lose the run.
3. Endpoint fence (rule 9): runtime proxy
   `*.prod.r.colab.dev` + `googleapis.com` only, never a
   `google.com` subdomain. Credentials stay in the approved
   connector/Secure Vault; this directory's script holds none.

### While it runs

4. Check at `clamp(idle/6, 1, 15)` minutes (90 min idle -> every
   15). A check means verifying real progress: output advanced,
   checkpoint timestamp/hash fresh, no error state. Log each
   check with elapsed time; silence is not a status.
5. On a failed check (unreachable, stalled, auth error): retry
   sooner (halving, floor 5 min — never hammer), and distinguish
   causes before acting: an expired proxy token / 401 is not a
   reclaimed runtime, and a reclaimed runtime is not fixed by
   refreshing a token. Test the actual route, report the tested
   result.
6. Stop conditions, whichever comes first: 3 consecutive failed
   checks, or `idle_deadline - checkpoint_lead` with no recorded
   activity, or the hard max-runtime cap. On any of them:
   checkpoint, record what is done/owed, stop the runtime (frees
   quota), and resume from checkpoint in a fresh session if the
   work is still authorised. Do not raise the failure limit to
   wait out a dead runtime.

### After

7. Record in the run write-up: budgets used, checks made,
   failures and their diagnosed cause, checkpoint hash, verdict
   (`stop_max_runtime` / `checkpoint_and_stop` / completed), and
   machine+thread label for any numbers (`[Colab tN]`, never
   compared across machines). If the idle assumption proved
   wrong, update the input for the next run — that is a finding,
   not a reason to fabricate activity.

## Simulator

`keepalive.py` (stdlib only: argparse/random/re/sys) plans and
simulates the schedule; `--live` is refused (exit 2). Outcomes
cycle with the last repeating, so `--simulate fail` is the
all-failure timeline and `--simulate ok,ok,fail,fail,ok` a
recovery. `test_keepalive.py`: 9 tests, run with
`python3 -m unittest test_keepalive -v` in this directory.

## Hypotheses checked

Local dry-runs only [VM], 2026-12-28; no Colab connection.

| # | Predicted | Measured | Verdict |
|---|-----------|----------|---------|
| H1 | >=3 checks before idle deadline at idle 30/60/90 | interval 5/10/15 min; 4/9/14 checks before deadline (all-fail, failure limit raised to expose the full schedule) | held |
| H2 | only `*.prod.r.colab.dev` / `*.googleapis.com` https, no userinfo; all `google.com` + lookalikes rejected | 4 accepted, 7 rejected incl. `colab.research.google.com`, `evilprod.r.colab.dev`, `x.prod.r.colab.dev.evil.example`, userinfo, http | held |
| H3 | no network imports, no env reads, `--live` refused non-zero | imports are argparse/random/re/sys only; static scan test green; `--live` exit 2 with REFUSED | held |
| H4 | all-fail `CHECKPOINT_AND_STOP` by deadline-lead; never past max-runtime | default all-fail stops t+27.5m (3-failure rule, deadline-lead was 80m); with limit raised, checkpoint exactly at 20/50/80m for idle 30/60/90; ok-run stops exactly at 120m cap, no event past it | held |
| H5 | identical inputs -> byte-identical timeline | two CLI runs with `--jitter-min 2 --seed 97` diff-clean; unit test equal | held |

Finding during implementation: the first retry floor (1 min)
scheduled 56 checks before a 90 min deadline if the failure
limit were raised — hammering a dead runtime. Floor raised to
5 min (14 checks) before the checked runs above; the procedure
also says never raise the failure limit. Nothing here validates
any real Colab idle timeout: that number stays an operator
input to confirm in an authorised live session.
