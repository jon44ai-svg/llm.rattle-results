# Tools board recount validator (s549)

Row s549 "Tools board recount validator" (group Refill 2026-12-28:
tools). Disjoint dir `tools-board-recount-s549/` only; no kanban /
STATUS / shipped-engine / notebook edits from this worker, no
download, no VNNI, no promotion. Jon go-ahead overnight 2026-12-28.

## Why / scope

Board truth is `.kanban/items.jsonl` (last line per id wins) plus
append-only `.kanban/events.jsonl` (CLAUDE.md). Rule 7 (todo <= 10
-> refill to >= 100) and every wave claim/done decision depend on a
recount being right, and recounts have been ad-hoc jq/awk plus
`tools/kanban_status.py` (counts + title-reuse/unknown-status
warnings only). A wrong recount fires or misses a refill, double-
claims a row, or reports done/todo totals Jon then acts on.

`validate.py` (stdlib only, read-only, deterministic) is the
stronger validator:

- Independent recount: last-line-wins counts by status/owner,
  total, max n, rule-7 verdict.
- Cross-check: runs `tools/kanban_status.py --json` as a second
  implementation and requires exact agreement on counts, total
  and refill flag (disagreement = error).
- Schema errors (exit 1): unparseable JSON line, missing fields,
  id not `s<n>` or n != id number, status outside
  todo|doing|blocked|done, unparseable `updated`, duplicate n
  across ids, event line unparseable / missing fields / id not
  on the board.
- Warnings (exit 0 unless `--strict`): title or n changed for an
  id (id reuse), per-id `updated` going backwards, live row
  `updated` in the future, gaps in the n sequence, duplicate
  titles among live rows, unknown owner, doing row without
  owner/branch, todo row owned by someone, done row without a
  note, status regression (done -> non-done), event type outside
  the CLAUDE enum claim|progress|done|blocked, and latest event
  for an id disagreeing with its live status.
- `--self-test`: synthetic fixtures planting each error/warning
  class plus a clean board; asserts detection and exit codes.
- `--json` machine-readable report; default human report.

It never writes `.kanban/` — fixing/refilling is the parent's call.

## Hypotheses

Written before `validate.py` ran on the real board (CLAUDE rule
12). Counts, not speeds; no machine/thread label applies. Board
state at claim: s549 doing/quill/quill/s549 (wave32); refill rows
run to s559.

- H1 (two implementations agree): validator counts/total/refill
  exactly match `tools/kanban_status.py --json`. Why: both are
  last-line-wins over the same file; disagreement would mean one
  parser silently drops/duplicates rows.
- H2 (schema is clean): 0 schema errors on the real board. Why:
  rows are appended by scripts/agents copying prior lines; JSON
  and id/n/status should never have broken unnoticed.
- H3 (ids near-contiguous): max n = 559 and gaps in 1..559 <= 5.
  Why: refills append fresh ids continuing from highest n; only
  early hand-made rows could have skipped numbers.
- H4 (event enum drifted): events contain >= 1 event type outside
  claim|progress|done|blocked (e.g. refill), but 0 events point
  at ids not on the board. Why: CLAUDE rule 7 itself says append
  a "refill" event, contradicting its own enum; ids are copied
  from rows, so dangling ids should not exist.
- H5 (events lag items): >= 10 live rows whose latest event
  disagrees with live status (or that have no event at all).
  Why: wave outcome lines are appended to items.jsonl in bulk;
  per-row done events are the step most easily skipped, so
  events.jsonl is an audit trail with holes, not a second truth.
- H6 (future timestamps): >= 5 live rows have `updated` after
  the validator's run time. Why: wave claim lines are stamped
  with planned wave times (s549 itself: 08:50) ahead of the
  actual overnight clock (~05:33 IST), so `updated` cannot be
  trusted for staleness/claim-expiry decisions as-is.
- H7 (no live duplicates): 0 duplicate titles among live rows
  and 0 title changes per id. Why: refill rule says check titles
  before adding; id reuse would have been caught by
  kanban_status warnings by now.
- H8 (rule 7 fires): live todo <= 10, so the refill verdict is
  FIRES. Why: wave32 claimed s549-s553 of the s540-s559 refill,
  leaving only s554-s559 (6 rows) plus any older todo; if older
  todo pushes it over 10, the queue is healthier than the wave
  cadence suggests.
- H9 (self-test catches plants): every planted defect class in
  `--self-test` is detected, the clean fixture passes with no
  errors/warnings, and exit codes are 1 on errors / 0 clean /
  1 on warnings only under `--strict`. Why: a validator that
  cannot catch synthetic corruption proves nothing about the
  real board.

## Findings (validate.py, run.txt, results.json)

Run 2026-12-28T03:34:56Z (05:34 IST). Self-test 21/21. Real board:
**todo 17, doing 16, blocked 6, done 520, total 559, max_n 559**,
items 1409 lines, events 1086 lines, owners jewel 270 / quill 245
/ claude 22 / unassigned 16 / commandcode 6. Cross-check vs
`tools/kanban_status.py --json`: AGREES exactly (counts, total,
refill). Rule 7: todo 17 > 10, **no refill** — but only 6 of the
17 todo are the fresh refill tail (s554-s559); the other 11 are
older rows (s32, s69, s167, s168, s179, s416, s420, s442, s444,
s445, s454-jewel), several of them stale/duplicate candidates
(s69/s167/s168/s179 were already flagged in s249/s341 queue
hygiene), so the effective fresh queue is thinner than 17.
Doing 16 includes 11 rows outside wave32 (s460, s472, s480, s490,
s520-s526, s547) — stale-claim candidates the parent should
reconcile; this worker did not touch them.

Errors: 0 after one documented refinement. First run flagged 10
event-schema errors; inspection showed 9 are board-level events
(seed/add/refill/announce/note) that legitimately carry no row id,
and 1 (events:27) is a prose event string with no id/detail.
Validator now allows board-level no-id events (counted: 9),
warns on the prose one, and still errors if a row event
(claim/progress/done/blocked/doing) lacks an id (plant-tested).

Warnings: 148 total, by class — `updated` in future 79,
`updated` went backwards per-id 41, title changed for an id 12,
event type outside CLAUDE enum 7 types (seed 1, add 8, refill 2,
announce 1, note 24, doing 4, one prose string), status
regression done->non-done 4 (s42, s181, s182, s332), todo but
owned 1 (s454/jewel, intentional), latest-event/status mismatch
14 rows, live rows with no event 43 (s1-s30 seeded without
events, plus s32/s167/s168/s416/s442/s444/s454 and unclaimed
s554-s559). No n gaps, no duplicate live titles, no dangling
event ids, no unknown owners/statuses, every doing row has
owner+branch, every done row has a note.

Two findings matter beyond hygiene:

1. **Timestamps are not trustworthy for staleness.** 79 live rows
   are future-dated (wave lines stamped with planned times up to
   08:50 while it was 05:34 IST) and 41 per-id updates go
   backwards (a later real update stamped earlier than the
   planned wave time). Any claim-expiry/stale-doing logic must
   use git/event order, not `updated`, until stamping is fixed.
2. **12 ids were repurposed with new titles**, including gated
   rows: s320 (Qwen3.5 hybrid layers for Qwen4) -> "Quiet kvauto
   shapepolicy", s321 (Q5_K kernel) -> "Sampler kvauto", s322
   (Q8_0 kernel) -> "Load kvauto", s308 (same Qwen3.5 title) ->
   "Promotion packet optstrict quiet"; also s181/s182/s188-s190/
   s284/s285/s332. The original gated work items no longer exist
   as rows — parent/Jon should decide whether to re-add them
   under fresh ids (this worker did not, disjoint scope). Id
   reuse also breaks title-based dedup and any external reference
   to those ids.

Recommended parent actions (not done here): run
`validate.py --strict` in wave wrap-up so new warning classes
surface; fix wave stamping to real time; re-add or formally
retire the repurposed gated rows; reconcile the 11 non-wave32
doing rows and 11 older todo rows. CLAUDE event enum should be
amended to include seed/add/refill/announce/note (rule 7 already
mandates "refill").

## Hypotheses checked

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1 | exact agreement with kanban_status | AGREES (17/16/6/520, total 559, refill false) | held | recount is trustworthy; two parsers, one truth |
| H2 | 0 schema errors | 0 after board-level-event refinement; first run 10, all 9+1 board-level/prose, 0 item errors | half-held | event schema in CLAUDE is incomplete, items schema is clean |
| H3 | max_n 559, gaps <=5 | max_n 559, gaps 0, total 559 | held | ids are a perfect 1..559 sequence |
| H4 | >=1 extra event type, 0 dangling ids | 7 extra types (41 events), 0 dangling | held | amend CLAUDE enum; ids never dangle |
| H5 | >=10 event/status mismatches or no-event rows | 14 mismatches + 43 no-event = 57 | held | events are a holey audit trail, not second truth |
| H6 | >=5 future-dated live rows | 79 future, plus 41 backwards | held, far worse | `updated` unusable for staleness/claim-expiry |
| H7 | 0 duplicate live titles, 0 title changes | duplicates 0, but title changes 12 (incl. gated s320-s322) | half-failed | id repurposing is real and ate gated rows; re-add/retire decision needed |
| H8 | todo <=10, rule 7 fires | todo 17 (6 fresh + 11 older), no refill | failed | queue healthier on paper than in fresh work; stale todo inflates the count |
| H9 | self-test catches all plants, exit codes right | 21/21, clean exit 0, errors exit 1, strict-on-warnings exit 1 | held | validator is gate-worthy |

Net: the recount itself is solid (H1/H3), the board's metadata
around it is not — timestamps (H6), event completeness (H5),
event enum (H4) and id repurposing (H7) are the gaps, and the
todo count overstates fresh queue depth (H8).
