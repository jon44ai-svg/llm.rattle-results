#!/usr/bin/env python3
"""Summarize results-partial.json -> results.json + summary.txt.
Needed because run.py's summary crashed on the OOM-killed r1 A run
(pp=None); completed runs only, paired rounds with both arms."""
import json, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results-partial.json")))
rs = [r for r in d["runs"] if r["rc"] == 0]
lines, summ = [], {"medians": {}, "paired": {},
                   "completed": len(rs), "attempted": len(d["runs"])}
for arm in ("A_orig64", "B_rep128"):
    for metric in ("pp", "tg", "peak_hwm_kb", "load_s", "repack_s", "wall_s"):
        vals = [r[metric] for r in rs if r["arm"] == arm]
        summ["medians"][f"{arm}_{metric}"] = {"vals": vals,
                                              "median": statistics.median(vals)}
        lines.append(f"[VM t1] {arm} {metric}: vals={vals} "
                     f"median={statistics.median(vals)}")
for metric in ("pp", "tg", "peak_hwm_kb", "load_s", "repack_s", "wall_s"):
    paired = []
    for i in range(1, 6):
        a = [r[metric] for r in rs if r["arm"] == "A_orig64" and r["round"] == i]
        b = [r[metric] for r in rs if r["arm"] == "B_rep128" and r["round"] == i]
        if a and b:
            paired.append(round(a[0] / b[0], 4))
    e = {"paired": paired, "paired_median": round(statistics.median(paired), 4),
         "spread": round(max(paired) - min(paired), 4), "rounds": len(paired)}
    summ["paired"][f"A_orig64/B_rep128_{metric}"] = e
    lines.append(f"[VM t1] ratio A_orig64/B_rep128 {metric}: paired={paired} "
                 f"paired_median={e['paired_median']} spread={e['spread']}")
diffs = []
for i in range(1, 6):
    a = [r["peak_hwm_kb"] for r in rs if r["arm"] == "A_orig64" and r["round"] == i]
    b = [r["peak_hwm_kb"] for r in rs if r["arm"] == "B_rep128" and r["round"] == i]
    if a and b:
        diffs.append(a[0] - b[0])
lines.append(f"[VM t1] peak_hwm A-B diff KiB: paired={diffs} "
             f"median={statistics.median(diffs)}")
lines.append(f"gen_sha completed: {sorted({r['gen_sha'] for r in rs})} "
             f"completed={len(rs)}/{len(d['runs'])}")
lines.append(f"A end rss_kb med={statistics.median([r['rss']['end']['rss_kb'] for r in rs if r['arm']=='A_orig64'])} "
             f"B end rss_kb med={statistics.median([r['rss']['end']['rss_kb'] for r in rs if r['arm']=='B_rep128'])}")
loads = [float(r["load_before"][0]) for r in d["runs"]]
waits = [r["idle"]["wait_s"] for r in d["runs"]]
timeouts = sum(1 for r in d["runs"] if r["idle"]["timeout"])
lines.append(f"load_before_1m: {loads} max={max(loads)} idle_waits_s={waits} "
             f"total_wait_s={round(sum(waits),1)} timeouts={timeouts} "
             f"quiet_gate={'PASS' if max(loads) <= 2.0 and timeouts == 0 else 'FAILED'}")
lines.append(f"steal_delta_ticks: {[r['steal_delta_ticks'] for r in d['runs']]}")
lines.append(f"rc: {[r['rc'] for r in d['runs']]}")
summary = "\n".join(lines)
print(summary)
json.dump({"meta": d["meta"], "runs": d["runs"], "summary": summ},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")
