#!/usr/bin/env python3
"""s549 board recount validator. Read-only; stdlib only.

Independent last-line-wins recount of .kanban/items.jsonl, schema /
invariant validation of items + events, and exact cross-check
against tools/kanban_status.py --json. Never writes .kanban.

Usage:
  validate.py [--items .kanban/items.jsonl] [--events .kanban/events.jsonl]
              [--json] [--strict] [--no-compare] [--now ISO8601]
  validate.py --self-test

Exit: 1 on schema/cross-check errors (or warnings under --strict),
else 0.
"""
import argparse, collections, datetime, json, os, re, subprocess, sys

STATUSES = ("todo", "doing", "blocked", "done")
OWNERS = ("quill", "claude", "commandcode", "jewel", "unassigned")
EVENT_TYPES = ("claim", "progress", "done", "blocked")
# Board-level events legitimately carry no row id (seed/refill/add/
# announce/note in the real log); row events must have one.
BOARD_EVENTS = ("seed", "add", "refill", "announce", "note")
# latest event expected per live status (progress is neutral: skip)
EVENT_FOR_STATUS = {"doing": {"claim", "progress"},
                    "done": {"done"}, "blocked": {"blocked"}}
ITEM_FIELDS = ("id", "n", "title", "group", "status", "owner",
               "branch", "note", "updated")
EVENT_FIELDS = ("ts", "actor", "event", "id", "detail")
REFILL_AT = 10


def parse_ts(s):
    try:
        return datetime.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def load_jsonl(path, errors, label):
    rows = []
    if not os.path.isfile(path):
        errors.append(f"{label}: missing file {path}")
        return rows
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append((lineno, json.loads(line)))
            except json.JSONDecodeError as e:
                errors.append(f"{label}:{lineno}: bad JSON: {e}")
    return rows


def validate(items_path, events_path, now, compare=True):
    errors, warnings = [], []
    item_lines = load_jsonl(items_path, errors, "items")
    event_lines = load_jsonl(events_path, errors, "events")

    live, seen_title, seen_n, last_updated, prev_status = {}, {}, {}, {}, {}
    for lineno, row in item_lines:
        if not isinstance(row, dict):
            errors.append(f"items:{lineno}: not an object")
            continue
        for k in ITEM_FIELDS:
            if k not in row:
                errors.append(f"items:{lineno}: missing field {k}")
        rid, n = row.get("id"), row.get("n")
        m = re.fullmatch(r"s(\d+)", rid or "")
        if not m:
            errors.append(f"items:{lineno}: bad id {rid!r}")
            continue
        if n != int(m.group(1)):
            errors.append(f"{rid}: n={n!r} != id number {m.group(1)}")
        if row.get("status") not in STATUSES:
            errors.append(f"{rid}: unknown status {row.get('status')!r}")
        if not str(row.get("title") or "").strip():
            errors.append(f"{rid}: empty title")
        ts = parse_ts(row.get("updated"))
        if ts is None:
            errors.append(f"{rid}: unparseable updated {row.get('updated')!r}")
        if rid in seen_title and seen_title[rid] != row.get("title"):
            warnings.append(f"{rid}: title changed "
                            f"{seen_title[rid]!r} -> {row.get('title')!r}")
        if rid in seen_n and seen_n[rid] != n:
            warnings.append(f"{rid}: n changed {seen_n[rid]} -> {n}")
        if rid in last_updated and ts and last_updated[rid] and \
                ts < last_updated[rid]:
            warnings.append(f"{rid}: updated went backwards "
                            f"{last_updated[rid].isoformat()} -> "
                            f"{ts.isoformat()}")
        if prev_status.get(rid) == "done" and row.get("status") != "done":
            warnings.append(f"{rid}: status regression done -> "
                            f"{row.get('status')}")
        seen_title[rid], seen_n[rid] = row.get("title"), n
        if ts:
            last_updated[rid] = ts
        prev_status[rid] = row.get("status")
        live[rid] = row  # last line wins

    counts = {s: 0 for s in STATUSES}
    owners = collections.Counter()
    for rid, row in live.items():
        if row.get("status") in counts:
            counts[row["status"]] += 1
        owners[row.get("owner")] += 1
        if row.get("owner") not in OWNERS:
            warnings.append(f"{rid}: unknown owner {row.get('owner')!r}")
        if row.get("status") == "doing" and \
                (row.get("owner") in (None, "unassigned")
                 or not row.get("branch")):
            warnings.append(f"{rid}: doing without owner/branch "
                            f"({row.get('owner')}/{row.get('branch')})")
        if row.get("status") == "todo" and \
                row.get("owner") not in (None, "unassigned"):
            warnings.append(f"{rid}: todo but owned by {row.get('owner')}")
        if row.get("status") == "done" and not row.get("note"):
            warnings.append(f"{rid}: done without note (evidence)")
        ts = parse_ts(row.get("updated"))
        if ts and now and ts > now:
            warnings.append(f"{rid}: updated in future "
                            f"{row.get('updated')} > {now.isoformat()}")
    ns = sorted(r["n"] for r in live.values() if isinstance(r.get("n"), int))
    dup_n = [n for n, c in collections.Counter(ns).items() if c > 1]
    for n in dup_n:
        errors.append(f"duplicate n={n} across ids")
    max_n = ns[-1] if ns else 0
    gaps = [n for n in range(1, max_n + 1) if n not in set(ns)]
    if gaps:
        warnings.append(f"n gaps ({len(gaps)}): {gaps[:20]}")
    titles = collections.Counter(r.get("title") for r in live.values())
    dup_titles = sorted(t for t, c in titles.items() if c > 1 and t)
    for t in dup_titles:
        warnings.append(f"duplicate live title {t!r}")

    event_types, latest_event, dangling = collections.Counter(), {}, []
    board_events = 0
    for lineno, ev in event_lines:
        if not isinstance(ev, dict):
            errors.append(f"events:{lineno}: not an object")
            continue
        for k in ("ts", "actor", "event"):
            if k not in ev:
                errors.append(f"events:{lineno}: missing field {k}")
        if "id" not in ev and ev.get("event") in EVENT_TYPES + ("doing",):
            errors.append(f"events:{lineno}: row event "
                          f"{ev.get('event')!r} missing id")
        elif "id" not in ev and ev.get("event") not in BOARD_EVENTS:
            warnings.append(f"events:{lineno}: board-level event with "
                            f"unrecognised type {ev.get('event')!r:.60}")
        if "detail" not in ev:
            warnings.append(f"events:{lineno}: missing detail")
        event_types[ev.get("event")] += 1
        if "id" not in ev:
            board_events += 1
        if parse_ts(ev.get("ts")) is None:
            errors.append(f"events:{lineno}: unparseable ts {ev.get('ts')!r}")
        eid = ev.get("id")
        if eid is not None and eid not in live:
            dangling.append(eid)
            errors.append(f"events:{lineno}: id {eid} not on board")
        if eid:
            latest_event[eid] = ev.get("event")
    extra_types = sorted(t for t in event_types if t not in EVENT_TYPES)
    for t in extra_types:
        warnings.append(f"event type outside CLAUDE enum: {t!r} "
                        f"x{event_types[t]}")
    mismatch, no_event = [], []
    for rid, row in live.items():
        st = row.get("status")
        if rid not in latest_event:
            no_event.append(rid)
        elif st in EVENT_FOR_STATUS and \
                latest_event[rid] not in EVENT_FOR_STATUS[st]:
            mismatch.append(f"{rid}:{st}/last-event={latest_event[rid]}")
    if mismatch:
        warnings.append(f"latest-event/status mismatch ({len(mismatch)}): "
                        + ", ".join(sorted(mismatch)[:20]))
    if no_event:
        warnings.append(f"live rows with no event ({len(no_event)}): "
                        + ", ".join(sorted(no_event,
                                           key=lambda x: int(x[1:]))[:20]))

    report = {
        "counts": counts, "total": len(live), "owners": dict(owners),
        "max_n": max_n, "n_gaps": gaps, "duplicate_titles": dup_titles,
        "item_lines": len(item_lines), "event_lines": len(event_lines),
        "event_types": dict(event_types), "extra_event_types": extra_types,
        "board_level_events": board_events,
        "dangling_event_ids": sorted(set(dangling)),
        "event_status_mismatch": sorted(mismatch),
        "rows_without_event": sorted(no_event, key=lambda x: int(x[1:])),
        "todo": counts["todo"], "refill_fires": counts["todo"] <= REFILL_AT,
        "errors": errors, "warnings": warnings,
    }

    def wclass(w):
        for key in ("updated in future", "updated went backwards",
                    "title changed", "status regression",
                    "event type outside", "latest-event/status mismatch",
                    "live rows with no event", "todo but owned",
                    "doing without", "done without", "duplicate live",
                    "n gaps", "unknown owner", "missing detail",
                    "unrecognised type"):
            if key in w:
                return key
        return "other"
    report["warning_classes"] = dict(collections.Counter(
        wclass(w) for w in warnings))

    if compare:
        # tools/kanban_status.py relative to repo root = two levels
        # above .kanban/items.jsonl; fall back to cwd.
        root = os.path.dirname(os.path.dirname(
            os.path.abspath(items_path)))
        tool = os.path.join(root, "tools", "kanban_status.py")
        if not os.path.isfile(tool):
            tool = os.path.join("tools", "kanban_status.py")
        try:
            out = subprocess.run(
                [sys.executable, tool, "--items", items_path, "--json"],
                capture_output=True, text=True, timeout=60)
            other = json.loads(out.stdout.strip().splitlines()[-1])
            agree = (other.get("counts") == counts
                     and other.get("total") == len(live)
                     and other.get("refill") == report["refill_fires"])
            report["kanban_status"] = other
            report["kanban_status_agrees"] = agree
            if not agree:
                errors.append(f"kanban_status disagreement: {other} vs "
                              f"counts={counts} total={len(live)}")
        except Exception as e:  # tool missing/broken is itself a finding
            report["kanban_status_agrees"] = False
            errors.append(f"kanban_status cross-check failed: {e}")
    return report


def row(n, status="todo", owner="unassigned", branch=None,
        note="x", updated="2026-12-28T01:00:00+02:00", title=None):
    return {"id": f"s{n}", "n": n, "title": title or f"T{n}",
            "group": "g", "status": status, "owner": owner,
            "branch": branch, "note": note, "updated": updated}


def self_test():
    import tempfile
    now = parse_ts("2026-12-28T05:33:00+02:00")
    cases = []

    def run(items, events, raw_items=None):
        with tempfile.TemporaryDirectory() as d:
            ip, ep = os.path.join(d, "items.jsonl"), os.path.join(d, "e.jsonl")
            with open(ip, "w") as f:
                f.write(raw_items if raw_items is not None else
                        "".join(json.dumps(r) + "\n" for r in items))
            with open(ep, "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in events))
            return validate(ip, ep, now, compare=False)

    def ev(eid, event="claim"):
        return {"ts": "2026-12-28T01:00:00+02:00", "actor": "quill",
                "event": event, "id": eid, "detail": "x"}

    clean = run([row(1, "done", "quill", "quill/s1"),
                 row(2, "doing", "quill", "quill/s2"), row(3)],
                [ev("s1", "done"), ev("s2"), ev("s3", "progress")])
    cases.append(("clean board: no errors/warnings",
                  not clean["errors"] and not clean["warnings"],
                  clean["errors"] + clean["warnings"]))
    cases.append(("clean counts/refill",
                  clean["counts"] == {"todo": 1, "doing": 1,
                                      "blocked": 0, "done": 1}
                  and clean["total"] == 3 and clean["refill_fires"],
                  clean["counts"]))
    # last-line-wins
    r = run([row(1), row(1, "done", "quill", "b")], [ev("s1", "done")])
    cases.append(("last line wins", r["counts"]["done"] == 1
                  and r["total"] == 1, r["counts"]))
    plants = [
        ("bad JSON", run([], [], raw_items="{nope\n"), "errors", "bad JSON"),
        ("id/n mismatch", run([dict(row(1), n=9)], []), "errors", "n=9"),
        ("unknown status", run([row(1, "weird")], []), "errors", "status"),
        ("missing field", run([{k: v for k, v in row(1).items()
                                if k != "title"}], []), "errors", "title"),
        ("bad updated", run([row(1, updated="soon")], []),
         "errors", "updated"),
        ("dangling event id", run([row(1)], [ev("s99")]),
         "errors", "not on board"),
        ("title change", run([row(1), row(1, title="Other")], []),
         "warnings", "title changed"),
        ("future updated",
         run([row(1, updated="2026-12-28T08:50:00+02:00")], []),
         "warnings", "future"),
        ("updated backwards",
         run([row(1, updated="2026-12-28T02:00:00+02:00"), row(1)], []),
         "warnings", "backwards"),
        ("done regression",
         run([row(1, "done", "quill", "b"), row(1)], []),
         "warnings", "regression"),
        ("n gap", run([row(1), row(3)], []), "warnings", "gaps"),
        ("duplicate title", run([row(1, title="X"), row(2, title="X")], []),
         "warnings", "duplicate live title"),
        ("doing w/o branch", run([row(1, "doing", "quill", None)], []),
         "warnings", "doing without"),
        ("extra event type", run([row(1)], [ev("s1", "refill")]),
         "warnings", "outside CLAUDE enum"),
        ("event/status mismatch",
         run([row(1, "done", "quill", "b")], [ev("s1", "claim")]),
         "warnings", "mismatch"),
        ("no event", run([row(1)], []), "warnings", "no event"),
        ("row event missing id",
         run([row(1)], [{"ts": "2026-12-28T01:00:00+02:00",
                         "actor": "quill", "event": "claim",
                         "detail": "x"}]),
         "errors", "missing id"),
    ]
    for name, rep, kind, needle in plants:
        cases.append((f"plant: {name}",
                      any(needle in x for x in rep[kind]), rep[kind]))
    bl = run([row(1)], [{"ts": "2026-12-28T01:00:00+02:00",
                         "actor": "quill", "event": "refill",
                         "detail": "added rows"}, ev("s1", "progress")])
    cases.append(("board-level refill event needs no id",
                  not bl["errors"] and bl["board_level_events"] == 1,
                  bl["errors"]))
    failed = [c for c in cases if not c[1]]
    for name, ok, detail in cases:
        print(f"{'ok  ' if ok else 'FAIL'} {name}"
              + ("" if ok else f"  {detail}"))
    print(f"self-test {len(cases) - len(failed)}/{len(cases)} passed")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", default=".kanban/items.jsonl")
    ap.add_argument("--events", default=".kanban/events.jsonl")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="warnings also exit 1")
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--now", default=None,
                    help="ISO8601 'now' for future-timestamp check")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    now = parse_ts(a.now) if a.now else \
        datetime.datetime.now(datetime.timezone.utc).astimezone()
    if a.now and now is None:
        print(f"bad --now {a.now!r}", file=sys.stderr)
        return 2
    rep = validate(a.items, a.events, now, compare=not a.no_compare)
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        c = rep["counts"]
        print("  ".join(f"{s} {c[s]}" for s in STATUSES)
              + f"  total {rep['total']}  max_n {rep['max_n']}")
        print(f"lines: items {rep['item_lines']} events "
              f"{rep['event_lines']}  owners {rep['owners']}")
        print(f"event types {rep['event_types']} "
              f"(board-level, no id: {rep['board_level_events']})")
        print(f"warning classes {rep['warning_classes']}")
        print("rule 7 FIRES: todo <= 10 -> refill to >=100 todo"
              if rep["refill_fires"] else
              f"rule 7: todo {rep['todo']} > 10 -> no refill")
        if "kanban_status_agrees" in rep:
            print("kanban_status cross-check: "
                  + ("AGREES" if rep["kanban_status_agrees"]
                     else "DISAGREES"))
        for e in rep["errors"]:
            print(f"ERROR {e}")
        for w in rep["warnings"]:
            print(f"warn  {w}")
        print(f"errors {len(rep['errors'])} warnings "
              f"{len(rep['warnings'])}")
    if rep["errors"] or (a.strict and rep["warnings"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
