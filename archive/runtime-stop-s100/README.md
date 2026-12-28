# s100 — Stop Colab runtime at end: procedure + dry-run gate

Status: procedure + dry-run planner only. **Nothing here connects to
Colab, stops a runtime, reads credentials, or contacts any
`google.com` subdomain.** The live stop is a separate, explicitly
authorised session through the approved connector. This row exists
because the 2026-12-26 overnight checklist item ("Stop Colab runtime
at end") outlived that run: the durable deliverable is a repeatable,
fail-closed gate an operator runs *before* unassigning, so a runtime
is never stopped with unexported state, a job still running, or the
wrong runtime identity — and "stopped" is never claimed on ambiguous
evidence.

Context that moved on (say it plainly): proved builds now also run
on [GH Actions], which has no runtime to stop. This procedure is
only live at the end of an actual Colab session (bench numbers
labelled `[Colab tN]`, or a proved build GH Actions cannot do).
Companion rows: s96 token refresh (`docs/COLAB-TOKEN-REFRESH.md`),
s97 keep-alive (`runtime-keepalive-s97/`), s98 cache re-export
(`docs/CACHE-REEXPORT-S98.md`).

## Hard rules (Jon)

1. **No `google.com` subdomains for Colab** (CLAUDE.md rule 9).
   Agent traffic only to the `*.prod.r.colab.dev` runtime proxy
   (exec-state) and `googleapis.com` endpoints. A tool that tries
   to route through a google.com host is stopped, not obeyed.
2. **Credentials live in the Secure Vault / custom connector
   only.** No token in chat, commits, notebook cells, logs, or
   plaintext files. This doc and its planner name no token values
   and no real runtime ids.
3. **Stopping is destructive to runtime-local state** (warm Bazel
   cache, downloaded GGUF, unexported logs). It therefore needs
   the same explicitness as any deletion: named runtime, named
   authorisation, verified checkpoint — or an explicit, separate
   discard authorisation. Silence is not authorisation.
4. Prefer in-place paste-in status cells over replacement
   notebooks when probing a warm runtime before stopping it
   (Jon, 2026-12-26).

## Hypotheses

Written before the planner was implemented or run (CLAUDE.md
rule 12, Jon 2026-12-27/28). All checks are local dry-runs [VM]
on synthetic inputs; no Colab connection, no `google.com`, no
credentials. The "experiment" is whether the stop decision can be
made a pure, fail-closed function of operator-supplied evidence.

- H1 (fail-closed gates): the planner emits a stop plan only when
  *every* gate holds — explicit stop authorisation, expected
  runtime id exactly matching the observed id, no job running,
  checkpoint exported *and* hash-verified (or a separate explicit
  discard authorisation), and cache disposition decided
  (re-exported per s98, waived, or not applicable because
  [GH Actions] cache is the copy of record). Removing any one
  gate flips the verdict to `REFUSE` naming that gate. Why: the
  overnight failure class is acting on partial evidence.
- H2 (404 is not proof of stopped): post-stop verification must
  not accept an exec-state `404` on `*.prod.r.colab.dev` as proof
  the runtime stopped — s96 established that 404 also means
  "proxy token expired, runtime alive, cache intact" (00:37 IST
  misread as runtime death; alive at 01:02 IST). Pass = the
  planner's verification step requires the runtime id to be
  *absent from `list_runtimes`* via googleapis, and classifies
  404-only evidence as `UNKNOWN`, never `STOPPED`.
- H3 (auth failure is not stopped either): a `401` on
  `list_runtimes` (OAuth layer, ~1 h token, s96) during
  verification yields `UNKNOWN — escalate per s96`, not a retry
  loop and not a stopped claim; a timeout/5xx yields `UNKNOWN`
  with at most one bounded re-probe. Pass = classifier cases.
- H4 (idempotence): if `list_runtimes` already lacks the expected
  id before any unassign, the verdict is `ALREADY_STOPPED` — a
  success no-op that emits no unassign step. Re-running the
  procedure after a completed stop must not error or stop
  anything else. Why: end-of-run cleanup gets re-run after
  compactions/restarts; it must be safe to repeat.
- H5 (host fence + dry-run purity): the endpoint validator
  accepts only `https` hosts ending in `.prod.r.colab.dev` or
  `.googleapis.com` (dot boundary), rejecting every `google.com`
  host, lookalikes, userinfo URLs, and plain `http`; the script
  imports no network module, reads no environment variables, and
  `--live` is refused with a non-zero exit. Why: same structural
  guarantee as s97 H2/H3 — dry-run by construction, not by flag.
- H6 (determinism + no identity leak): identical inputs produce
  byte-identical plan output, and the plan echoes the runtime id
  only as supplied by the operator (synthetic in tests) — the
  planner invents no ids, hosts, or timestamps. Why: a plan diff
  must mean the evidence changed, not the tool.

## Procedure (live session; not executed for this row)

### 0. Decide it is actually the end

- The work that needed Colab is done or checkpointed, and no
  other agent/session is using the runtime (check the run log /
  board claims first — stopping a shared runtime mid-proof is
  the expensive mistake). If in doubt, ask Jon; an idle runtime
  costs quota, a wrong stop costs the warm cache (~1904 s cold
  rebuild [Colab 2-core], s98) plus any unexported state.
- Record wall-clock time (IST), the expected runtime id (from
  the session log, not from memory), and who authorised the stop.

### 1. Export before you stop (in this order)

1. Quiesce: confirm no kernel/job is executing (exec-state probe
   via `*.prod.r.colab.dev`, in-place status cell, rule 4). A
   running job = wait or checkpoint-and-stop per s97, never
   unassign under it.
2. Checkpoint: copy out everything that exists only on the
   runtime — logs, bench results, hashes — and verify hashes on
   arrival. "It printed in the notebook" is not exported.
3. Cache disposition, one of: re-export per s98 (manifest +
   sha-verified restore), explicitly waived by Jon, or moot
   because [GH Actions] `actions/cache` holds the copy of
   record. Undecided = do not stop yet.
4. Dry-run the gate with the evidence gathered above:

   ```
   python3 runtime-stop-s100/stop_plan.py \
     --expected-runtime-id <id-from-session-log> \
     --observed-runtime-id <id-from-list_runtimes> \
     --authorised --no-job-running \
     --checkpoint-verified --cache waived \
     --endpoint https://<host>.prod.r.colab.dev
   ```

   `REFUSE` names the missing gate; fix the evidence, never
   override the gate. The only override-shaped input is
   `--discard-authorised`, which substitutes for
   `--checkpoint-verified` and must come from Jon explicitly —
   it is a different authorisation from `--authorised` (stop)
   on purpose, so one casual "yes" cannot mean both.

### 2. Stop (approved connector route only)

- Unassign exactly the expected runtime id through the Colab
  OAuth connector / MCP googleapis route (the recorded
  `list|assign|exec|unassign` surface, overnight log 23:37 IST).
  Never a google.com host (rule 1); if the connector tries one,
  stop and report instead of proceeding.
- One unassign attempt. On error, do not loop: classify per
  step 3 and escalate with symptom + time.

### 3. Verify stopped — absence, not silence

- Call `list_runtimes` via googleapis. Expected id absent =
  `STOPPED` (or `ALREADY_STOPPED` if it was absent before the
  unassign, H4). Id still present = not stopped; report, do not
  repeatedly unassign.
- Exec-state `404` alone proves nothing (H2: expired proxy
  token looks identical). `401` proves nothing about the
  runtime (H3: OAuth layer; follow s96, keep the GH Actions
  fallback armed). Timeout/5xx = `UNKNOWN`, one bounded
  re-probe, then escalate as unknown — never round unknown
  down to stopped in a report to Jon.
- Classify the evidence with the planner instead of eyeballing:

  ```
  python3 runtime-stop-s100/stop_plan.py --classify \
    --expected-runtime-id <id> --list-runtimes absent|present|401|timeout \
    --exec-state ok|404|timeout
  ```

### 4. Record

- In the run write-up: stop authorisation (who/when IST),
  checkpoint + cache disposition with hashes, unassign outcome,
  verification evidence (list_runtimes result, not just 404),
  final verdict (`STOPPED` / `ALREADY_STOPPED` / `UNKNOWN` +
  escalation). Hosts and status codes only — no tokens.
- Any `[Colab tN]` numbers from the session keep their labels;
  stopping the runtime ends same-session comparability, so
  paired ggml ratios must already have been captured before
  step 2, not promised after it.

## Planner

`stop_plan.py` (stdlib only, no network imports, `--live`
refused) turns operator-supplied evidence into a plan or a
refusal, and classifies post-stop evidence. It performs no
action: every input is something the operator observed through
the approved connector, every output is text. Tests:
`python3 -m unittest test_stop_plan -v` in this directory.

## Hypotheses checked

Local dry-runs only [VM], 2026-12-28; no Colab connection, no
`google.com`, no credentials. Hypotheses were committed first
(`860466e`) before the planner existed.
`python3 -m unittest test_stop_plan -v`: **17 tests, OK**, plus
CLI smokes (PLAN exit 0, id-mismatch REFUSE exit 1, classify
absent+404 STOPPED exit 0, `--live` REFUSED exit 2).

| # | Predicted | Measured [VM synthetic] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | plan only with every gate; removing one → REFUSE naming it | 8 single-gate removals (authorised, observed-id, id-match, no-job, checkpoint, cache, endpoint, google.com endpoint) each REFUSE naming the gate; discard substitutes for checkpoint but not for stop authorisation; all 3 cache dispositions accepted | held | stop decision is a pure fail-closed function of evidence; no override flag exists |
| H2 | 404-only never proves stopped; absence from `list_runtimes` is the proof | classify unknown+404 → UNKNOWN (exit 1); absent+404 → STOPPED; present+404 → NOT_STOPPED; absent+exec-ok → UNKNOWN (contradictory) | held | step 3 verification wording is enforced by the classifier, not operator memory of s96 |
| H3 | 401/timeout → UNKNOWN + escalate, no retry loop, no stopped claim | both classify UNKNOWN; plan mode with list=401/timeout/unknown → UNKNOWN (identity unverifiable, no blind unassign) | held | auth failure can no longer be misreported as a completed stop |
| H4 | already absent → ALREADY_STOPPED success no-op, no unassign step | plan mode absent with all other gates missing → ALREADY_STOPPED, no unassign line; classify phase=before absent → ALREADY_STOPPED | held | end-of-run cleanup is safe to re-run after compaction/restart |
| H5 | host fence + no network/env surface + `--live` refused | 4 accepted, 7 rejected (incl. `colab.research.google.com`, lookalikes, userinfo, http); imports argparse/re/sys only; `--live` exit 2 REFUSED | held | dry-run is structural, same guarantee as s97 |
| H6 | byte-identical repeat output; no invented ids/hosts/timestamps | two CLI PLAN runs byte-identical; output echoes only operator-supplied id/endpoint | held | plan diff = evidence diff |

Finding during implementation: the first purity scan banned the
substring `environ`, which matched the planner's own docstring
("environment variables") and failed 1/17 — scan narrowed to
`os.environ`/`getenv`/`import os`, after which 17/17 green. The
gate logic itself needed no changes.

Not measured / not claimed: any live unassign, real
`list_runtimes` behaviour, or current connector routing. Those
need an authorised live Colab session with Jon's stop
authorisation; [GH Actions] sessions need none of this. s100's
remaining live action is therefore conditional on a future Colab
session ending, not pending routine work — coordinator may close
the row on this procedure+planner or keep it for that session.
