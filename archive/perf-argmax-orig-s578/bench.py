#!/usr/bin/env python3
"""s578 paired bench [VM t1]: base/cand/baseAA x pp16/pp128 orig-drop.
Hypotheses in README.md pre-registered. Verify (exactness) first."""
import hashlib, json, os, re, statistics, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/workspace")
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(HERE, "..", "engine-v19-kvauto",
                        "ids_pp128.txt")).read().split()
assert len(IDS) == 128
EXE = {"base": "/tmp/s578/engine_s578base",
       "cand": "/tmp/s578/engine_s578cand",
       "baseAA": "/tmp/s578/engine_s578base"}

def parse(t):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", t)
    gen = [l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
    chunks = [float(x) for x in
              re.findall(r"chunk pos=\d+ .*? ms=([\d.]+)", t)]
    return {"pp_s": float(m.group(2)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
            "gen_n": len(gen), "chunks_ms": chunks,
            "paris": "Paris" in t}

def run(tag, exe, args):
    out = os.path.join(HERE, f"run_{tag}.txt")
    l0 = open("/proc/loadavg").read().split()[:3]
    t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + exe + " <model> " +
                " ".join("<ids>" if a.startswith("198,") or
                         a.count(",") > 8 else a for a in args) + "\n")
        f.flush()
        rc = subprocess.run(["taskset", "-c", "3", exe, MODEL] + args,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    r = parse(open(out).read())
    r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2),
             load_before=l0)
    print(json.dumps(r), flush=True)
    return r

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00",
                                   time.gmtime(time.time() + 7200)),
        "model_sha256": sha(MODEL),
        "base_sha256": sha(EXE["base"]), "cand_sha256": sha(EXE["cand"]),
        "loadavg_start": open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta), flush=True)

OD = ["--prefill", "orig-drop", "--chunk", "64"]
verify = {}
cases = {
    "pp128gen128": ["--ids", ",".join(IDS), "--gen", "128"] + OD,
    "pp16gen32": ["--ids", ",".join(IDS[:16]), "--gen", "32"] + OD,
    "paris32": ["--prompt", "What is the capital of France?",
                "--gen", "32", "--prefill", "orig-drop"],
    "temp07": ["--ids", ",".join(IDS[:16]), "--gen", "32",
               "--temp", "0.7", "--seed", "42"] + OD,
    "debug": ["--ids", ",".join(IDS[:16]), "--gen", "4",
              "--debug"] + OD,
    "score": ["--ids", ",".join(IDS[:16]), "--gen", "1",
              "--score"] + OD,
}
for name, args in cases.items():
    for who in ("base", "cand"):
        verify[f"{name}_{who}"] = run(f"verify_{name}_{who}",
                                      EXE[who], args)
# debug/score full-output identity modulo timing/rss lines
def norm(tag):
    lines = open(os.path.join(HERE, f"run_verify_{tag}.txt")).readlines()
    keep = [l for l in lines[1:] if not l.startswith(
        ("timing", "chunk", "rss", "weights", "total", "step_ms"))]
    return hashlib.sha256("".join(keep).encode()).hexdigest()[:12]
for name in ("debug", "score", "temp07"):
    print(name, "norm_sha base/cand",
          norm(f"{name}_base"), norm(f"{name}_cand"), flush=True)

shapes = {"pp16": ["--ids", ",".join(IDS[:16]), "--gen", "1"] + OD,
          "pp128": ["--ids", ",".join(IDS), "--gen", "8"] + OD}
names = ["base", "cand", "baseAA"]
results = []
for rnd in range(1, 8):
    order = names[rnd % 3:] + names[:rnd % 3]
    for shape, args in shapes.items():
        for pos, name in enumerate(order, 1):
            r = run(f"t1_{shape}_r{rnd}p{pos}_{name}", EXE[name], args)
            r.update(name=name, shape=shape, round=rnd, pos=pos)
            results.append(r)

summ = {"meta": meta, "verify": verify, "results": results,
        "paired": {}}
lines = []
for shape in shapes:
    for metric in ("pp_s", "tg"):
        for who in ("cand", "baseAA"):
            ratios, deltas = [], []
            for rnd in range(1, 8):
                b = [r for r in results if r["shape"] == shape
                     and r["round"] == rnd and r["name"] == "base"][0]
                c = [r for r in results if r["shape"] == shape
                     and r["round"] == rnd and r["name"] == who][0]
                if b[metric] and c[metric] and b[metric] > 0 and c[metric] > 0:
                    ratios.append(round(c[metric] / b[metric], 4))
                    deltas.append(round(c[metric] - b[metric], 4))
            med = statistics.median(ratios)
            summ["paired"][f"{shape}_{metric}_{who}"] = {
                "ratios": ratios, "median": med, "deltas": deltas,
                "delta_median": statistics.median(deltas)}
            lines.append(f"[VM t1] {shape} {metric} {who}/base "
                         f"paired={ratios} median={med:.4f} "
                         f"delta_median={statistics.median(deltas)}")
    # chunk deltas pp128: first vs last
    if shape == "pp128":
        for ci, lab in ((0, "chunk0"), (-1, "chunkLast")):
            ratios, deltas = [], []
            for rnd in range(1, 8):
                b = [r for r in results if r["shape"] == shape
                     and r["round"] == rnd and r["name"] == "base"][0]
                c = [r for r in results if r["shape"] == shape
                     and r["round"] == rnd and r["name"] == "cand"][0]
                ratios.append(round(c["chunks_ms"][ci] /
                                    b["chunks_ms"][ci], 4))
                deltas.append(round(c["chunks_ms"][ci] -
                                    b["chunks_ms"][ci], 1))
            lines.append(f"[VM t1] pp128 {lab} cand/base paired="
                         f"{ratios} median={statistics.median(ratios):.4f} "
                         f"delta_ms_median={statistics.median(deltas)}")
            summ["paired"][f"pp128_{lab}_cand"] = {
                "ratios": ratios, "median": statistics.median(ratios),
                "deltas_ms": deltas,
                "delta_median": statistics.median(deltas)}
for name in cases:
    lines.append(f"verify {name} gen_sha base="
                 f"{verify[name+'_base']['gen_sha']} cand="
                 f"{verify[name+'_cand']['gen_sha']} paris="
                 f"{verify[name+'_base']['paris']}/"
                 f"{verify[name+'_cand']['paris']}")
open(os.path.join(HERE, "results.json"), "w").write(
    json.dumps(summ, indent=1))
open(os.path.join(HERE, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
