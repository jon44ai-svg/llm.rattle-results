#!/usr/bin/env python3
"""s548 bench-method audit: presence rates of method markers in
top-level experiment READMEs that make a speed claim. Stdlib only."""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEED = re.compile(r"tok/s|Gelem/s|GB/s|ms/token|ns/elem")
MARKERS = {
 "hypotheses": re.compile(r"^## Hypotheses(?! checked)\b", re.M),
 "hypotheses_checked": re.compile(r"^## Hypotheses checked", re.M),
 "machine_thread_label": re.compile(r"\[(VM|Colab|GH Actions|Runpod|phone|PC)[^\]]*t\d"),
 "load_note": re.compile(r"loadavg|steal|contended|quiet", re.I),
 "paired_interleaved": re.compile(r"paired|interleav|latin.square", re.I),
 "median": re.compile(r"median", re.I),
 "aa_spread": re.compile(r"A/A|same-arm|spread gate|noise floor|A/A spread", re.I),
 "exactness_gate": re.compile(r"bit-identical|gen_sha|\bexact\b", re.I),
 "pinned_reference": re.compile(r"b\d{4,}|sha256|gen_sha|pinned", re.I),
 "warmup": re.compile(r"warmup|warm-up|warm ", re.I),
 "reps_rounds": re.compile(r"\b\d+\s*(rounds|reps|repetitions|runs)\b|median of", re.I),
}
corpus = []
for name in sorted(os.listdir(ROOT)):
    d = os.path.join(ROOT, name)
    readme = os.path.join(d, "README.md")
    if not os.path.isdir(d) or name.startswith(".") or not os.path.isfile(readme):
        continue
    if name == "docs-bench-method-audit-s548":
        continue
    text = open(readme, errors="replace").read()
    if not SPEED.search(text):
        continue
    files = os.listdir(d)
    row = {"dir": name,
           "script": any(f.endswith((".py", ".sh", ".rattle")) for f in files),
           "raw_results": any(f.startswith(("results", "run", "summary")) for f in files)}
    for k, rx in MARKERS.items():
        row[k] = bool(rx.search(text))
    corpus.append(row)

n = len(corpus)
def rate(k, sub=None):
    rows = sub if sub is not None else corpus
    c = sum(1 for r in rows if r[k])
    return c, len(rows), round(100 * c / len(rows), 1) if rows else 0.0

out = {"corpus_n": n, "rates": {}, "fair_lineage": {}, "dirs": corpus}
for k in list(MARKERS) + ["script", "raw_results"]:
    out["rates"][k] = rate(k)
both = [r for r in corpus if r["hypotheses"] and r["hypotheses_checked"]]
out["both_hyp_sections"] = (len(both), n, round(100 * len(both) / n, 1))
hyp = [r for r in corpus if r["hypotheses"]]
out["checked_given_hypotheses"] = rate("hypotheses_checked", hyp)
out["unchecked_hypotheses_dirs"] = [r["dir"] for r in hyp if not r["hypotheses_checked"]]
for fair in ["archive/bench-fair", "archive/bench-fair2", "archive/bench-fair3", "archive/bench-fair4", "archive/bench-fair5", "bench-fair6"]:
    r = next((x for x in corpus if x["dir"] == fair), None)
    if r:
        keys = [k for k in MARKERS if r[k]]
        out["fair_lineage"][fair] = {"marker_count": len(keys), "markers": keys,
                                     "missing": [k for k in MARKERS if not r[k]]}
# newest-wave proxy: dirs whose README has Hypotheses (post rule-12)
out["post_rule12_n"] = len(hyp)
for k in MARKERS:
    out.setdefault("post_rule12_rates", {})[k] = rate(k, hyp)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1)
print(f"corpus_n={n}")
for k, (c, d, p) in out["rates"].items():
    print(f"{k}: {c}/{d} = {p}%")
print("both_hyp_sections:", out["both_hyp_sections"])
print("checked_given_hypotheses:", out["checked_given_hypotheses"], out["unchecked_hypotheses_dirs"])
print("fair_lineage:", {k: (v["marker_count"], v["missing"]) for k, v in out["fair_lineage"].items()})
print("post_rule12_n:", len(hyp), {k: v[2] for k, v in out["post_rule12_rates"].items()})
