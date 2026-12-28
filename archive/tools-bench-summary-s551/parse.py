#!/usr/bin/env python3
"""s551: parse bench summary.txt dialects into records and recompute
stated medians / paired-medians / best / min / spread / ratios.

Stdlib only. Unparsed lines are reported, never dropped.
Usage: parse.py <file|dir>... [--json|--tsv] [--strict]
Exit: 1 under --strict on any recomputation mismatch or unparsed
non-empty line; 2 on usage/IO error; else 0.
"""
import argparse, json, re, statistics, sys
from pathlib import Path

NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
LIST = r"\[([^\]]*)\]"
LABEL = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
SHA = re.compile(r"\b[0-9a-f]{12}\b")


def num_list(s):
    out = []
    for tok in s.split(","):
        tok = tok.strip().strip("'\"")
        if re.fullmatch(NUM, tok):
            out.append(float(tok))
        elif tok:
            return None
    return out


def stated(rest, key):
    """(value, decimals) for key=<num> in rest, else None. Word-boundary
    so median= does not match paired_median= / median_ratio=."""
    m = re.search(r"(?<![\w])" + re.escape(key) + r"=(" + NUM + r")", rest)
    if not m:
        return None
    txt = m.group(1)
    dec = len(txt.split(".")[1]) if "." in txt else 0
    return float(txt), dec


def tol(val, dec):
    return max(0.5 * 10 ** -dec, 0.005, 0.001 * abs(val))


def check(rec, name, stated_pair, computed):
    if stated_pair is None or computed is None:
        return
    val, dec = stated_pair
    ok = abs(val - computed) <= tol(val, dec)
    rec["checks"].append({"field": name, "stated": val,
                          "computed": round(computed, 6), "ok": ok})
    if not ok:
        rec["mismatches"].append(
            f"{name}: stated {val} != computed {computed:.6g}")


def base(source, lineno, kind, dialect, label, raw):
    return {"source": source, "line": lineno, "kind": kind,
            "dialect": dialect, "label": label, "arm": None,
            "metric": None, "vals": None, "stated": {},
            "checks": [], "mismatches": [], "raw": raw}


def parse_line(source, lineno, raw):
    """-> list of records (usually 1; ctx lines yield 2)."""
    line = raw.strip()
    m = LABEL.match(line)
    label, rest = (m.group(1), m.group(2)) if m else (None, line)

    # meta: gen_sha / load / steal / checks lines carry no vals median
    if re.match(r"(gen_sha|load|steal|checks)(?=[\s_:])", rest) or (
            "gen_sha" in rest and "vals" not in rest
            and "paired" not in rest and "pp=" not in rest):
        r = base(source, lineno, "meta", "meta", label, raw)
        r["gen_sha"] = SHA.findall(line)
        return [r]

    # ctx=.. kv=.. pp=[..] tg=[..] pp_median=.. tg_median=..
    if rest.startswith("ctx=") and "pp=[" in rest:
        recs = []
        ctx = re.search(r"ctx=(\S+)", rest).group(1)
        kvm = re.search(r"kv=(\S+)", rest)
        kv = kvm.group(1) if kvm else "?"
        for metric in ("pp", "tg"):
            lm = re.search(metric + r"=" + LIST, rest)
            if not lm:
                continue
            r = base(source, lineno, "arm-metric", "ctx-kv", label, raw)
            r["arm"], r["metric"] = f"ctx{ctx}_{kv}", metric
            r["vals"] = num_list(lm.group(1))
            st = stated(rest, metric + "_median")
            if st:
                r["stated"]["median"] = st[0]
                check(r, "median", st, statistics.median(r["vals"]))
            recs.append(r)
        if recs:
            return recs

    # ratio: [ratio] A/B metric[: ] paired=[..] paired_median=.. [median=..]
    rm = re.match(r"(?:ratio\s+)?(\S+/\S+)\s+(\S+?)(?::\s*|\s+)(.*)$", rest)
    if rm and ("paired" in rest or "median" in rest):
        r = base(source, lineno, "ratio", "ratio", label, raw)
        r["arm"], r["metric"] = rm.group(1), rm.group(2)
        tail = rm.group(3)
        pm = re.search(r"paired(?:_by_round)?=" + LIST, tail)
        if pm and num_list(pm.group(1)) is not None:
            r["vals"] = num_list(pm.group(1))
            r["dialect"] = "ratio-paired"
        else:
            r["dialect"] = "ratio-median-only"
        for key, field in (("paired_median", "paired_median"),
                           ("median_ratio", "median_ratio"),
                           ("median", "median")):
            st = stated(tail, key)
            if st:
                r["stated"][field] = st[0]
                if field == "paired_median" and r["vals"]:
                    check(r, field, st, statistics.median(r["vals"]))
        if ("median" in r["stated"] and "paired_median" not in r["stated"]
                and r["vals"]):
            st = stated(tail, "median")
            check(r, "median_paired", st, statistics.median(r["vals"]))
        return [r]

    # arm-metric: [label] arm metric[:] vals|vals_by_round=[..] median=..
    vm = re.search(r"(vals_by_round|vals)=" + LIST, rest)
    if vm and num_list(vm.group(2)) is not None:
        head = rest[:vm.start()].strip().rstrip(":").strip()
        toks = head.split()
        colon = rest[:vm.start()].rstrip().endswith(":")
        r = base(source, lineno, "arm-metric", "label-colon", label, raw)
        if len(toks) >= 2:
            r["arm"], r["metric"] = toks[0], toks[1]
        elif len(toks) == 1 and label and len(label.split()) >= 2:
            r["arm"], r["metric"] = label.split()[-1], toks[0]
            r["dialect"] = "arm-in-label"
        else:
            return [base(source, lineno, "unparsed", "unparsed", label, raw)]
        if vm.group(1) == "vals_by_round":
            r["dialect"] = "vals_by_round"
        elif not colon and r["dialect"] == "label-colon":
            r["dialect"] = "no-colon"
        if label is None:
            r["dialect"] = "bare"
        r["vals"] = num_list(vm.group(2))
        tail = rest[vm.end():]
        med = statistics.median(r["vals"]) if r["vals"] else None
        for key in ("median", "best", "min"):
            st = stated(tail, key)
            if st:
                r["stated"][key] = st[0]
                comp = {"median": med, "best": max(r["vals"]),
                        "min": min(r["vals"])}[key]
                check(r, key, st, comp)
        sm = re.search(r"spread=(" + NUM + r")%", tail)
        if sm and med:
            st = (float(sm.group(1)),
                  len(sm.group(1).split(".")[1]) if "." in sm.group(1) else 0)
            r["stated"]["spread_pct"] = st[0]
            check(r, "spread_pct", st,
                  100.0 * (max(r["vals"]) - min(r["vals"])) / med)
        return [r]

    pm2 = re.match(r"(?:ctx=(\S+)\s+)?paired\s+(\S+/\S+)\s+(\w+)="
                   + LIST + r"(.*)$", rest)
    if pm2 and num_list(pm2.group(4)) is not None:
        r = base(source, lineno, "ratio", "ratio-paired", label, raw)
        r["arm"] = (f"ctx{pm2.group(1)}_" if pm2.group(1) else "") + pm2.group(2)
        r["metric"] = pm2.group(3)
        r["vals"] = num_list(pm2.group(4))
        st = stated(pm2.group(5), "median")
        if st:
            r["stated"]["paired_median"] = st[0]
            check(r, "paired_median", st, statistics.median(r["vals"]))
        st = stated(pm2.group(5), "mean")
        if st:
            r["stated"]["mean"] = st[0]
            check(r, "mean", st, statistics.fmean(r["vals"]))
        return [r]

    # generic series: <head> per-round=[..]|paired=[..] median=..
    sm = re.search(r"(?:per-round|paired|KiB)=" + LIST, rest)
    if sm and num_list(sm.group(1)) is not None:
        r = base(source, lineno, "series", "series", label, raw)
        r["arm"] = rest[:sm.start()].strip().rstrip(":")
        r["vals"] = num_list(sm.group(1))
        st = stated(rest[sm.end():], "median")
        if st:
            r["stated"]["median"] = st[0]
            check(r, "median", st, statistics.median(r["vals"]))
        return [r]

    # single-run key=value line (longgen): pp=.. dec=.. gen_sha=..
    if "pp=" in rest and "gen_sha=" in rest:
        r = base(source, lineno, "run", "kv-run", label, raw)
        r["arm"] = rest.split(":", 1)[0].strip()
        r["kv"] = {k: float(v) for k, v in
                   re.findall(r"(\w+)=(" + NUM + r")(?=[\s]|$)", rest)}
        r["gen_sha"] = SHA.findall(line)
        return [r]

    return [base(source, lineno, "unparsed", "unparsed", label, raw)]


def cross_check(recs):
    """Ratio median_ratio / paired vals vs the arm medians/vals in-file."""
    arms, by_name = {}, {}
    for r in recs:
        if r["kind"] == "arm-metric" and r["vals"]:
            arms.setdefault((r["label"], r["arm"], r["metric"]), r)
            by_name.setdefault((r["arm"], r["metric"]), []).append(r)
    for r in recs:
        if r["kind"] != "ratio" or "/" not in (r["arm"] or ""):
            continue
        num_name, den_name = r["arm"].split("/", 1)
        def lookup(name):
            hit = arms.get((r["label"], name, r["metric"]))
            if hit:
                return hit
            cands = by_name.get((name, r["metric"]), [])
            return cands[0] if len(cands) == 1 else None
        num, den = lookup(num_name), lookup(den_name)
        if not (num and den):
            continue
        st = r["stated"].get("median_ratio")
        if st is None and "paired_median" in r["stated"]:
            st = r["stated"].get("median")
        if st is not None:
            dec = len(str(st).split(".")[1]) if "." in str(st) else 0
            check(r, "median_ratio_vs_arms", (st, dec),
                  statistics.median(num["vals"]) /
                  statistics.median(den["vals"]))
        if r["vals"] and len(r["vals"]) == len(num["vals"]) == len(den["vals"]):
            for i, (p, a, b) in enumerate(zip(r["vals"], num["vals"],
                                              den["vals"])):
                if b and abs(p - a / b) > tol(p, 4):
                    r["mismatches"].append(
                        f"paired[{i}]: stated {p} != {a}/{b}={a/b:.6g}")


def parse_file(path):
    text = Path(path).read_text(errors="replace")
    if text.lstrip().startswith("{"):
        try:
            obj = json.loads(text)
            r = base(str(path), 1, "json", "json", None, "<json>")
            r["keys"] = sorted(obj) if isinstance(obj, dict) else []
            r["n_lines"] = text.count("\n") + 1
            return [r]
        except json.JSONDecodeError:
            pass
    recs = []
    for i, raw in enumerate(text.splitlines(), 1):
        if raw.strip():
            recs.extend(parse_line(str(path), i, raw))
    cross_check(recs)
    return recs


def collect(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():  # dir itself + immediate subdirs (corpus depth<=2)
            files += sorted(set(p.glob("summary*.txt"))
                            | set(p.glob("*/summary*.txt")))
        elif p.is_file():
            files.append(p)
        else:
            print(f"error: no such path {p}", file=sys.stderr)
            sys.exit(2)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--tsv", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    files = collect(a.paths)
    all_recs = [r for f in files for r in parse_file(f)]
    unparsed = [r for r in all_recs if r["kind"] == "unparsed"]
    bad = [r for r in all_recs if r["mismatches"]]
    for r in bad:
        for msg in r["mismatches"]:
            print(f"MISMATCH {r['source']}:{r['line']} {msg}",
                  file=sys.stderr)
    if a.json:
        print(json.dumps(all_recs, indent=1))
    elif a.tsv:
        print("source\tline\tlabel\tkind\tarm\tmetric\tn\tmedian\tstated")
        for r in all_recs:
            if r["kind"] in ("arm-metric", "ratio", "series") and r["vals"]:
                print("\t".join(str(x) for x in (
                    r["source"], r["line"], r["label"], r["kind"],
                    r["arm"], r["metric"], len(r["vals"]),
                    round(statistics.median(r["vals"]), 6),
                    r["stated"].get("median",
                                    r["stated"].get("paired_median", "")))))
    else:
        from collections import Counter
        kinds, dialects = Counter(), Counter()
        for r in all_recs:
            kinds[r["kind"]] += 1
            dialects[r["dialect"]] += 1
        print(f"files={len(files)} records={len(all_recs)} "
              f"unparsed={len(unparsed)} mismatch_records={len(bad)}")
        print("kinds:", dict(sorted(kinds.items())))
        print("dialects:", dict(sorted(dialects.items())))
        per_file = Counter(r["source"] for r in unparsed)
        for src, n in per_file.most_common(10):
            print(f"unparsed {n:3d}  {src}")
    return 1 if (a.strict and (unparsed or bad)) else 0


if __name__ == "__main__":
    sys.exit(main())
