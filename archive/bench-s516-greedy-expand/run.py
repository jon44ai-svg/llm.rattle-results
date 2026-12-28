#!/usr/bin/env python3
"""s516: greedy ggml diff expand 3->16 prompts, gen64 [VM t1].
Hypotheses pre-registered in README.md (committed before this run).
Arms: A kvauto f32, A16 kvauto f16, C ggml default, C32 ggml kvf32/noFA."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WS = os.path.expanduser("~/workspace"); OUT = "/tmp/s516"; os.makedirs(OUT, exist_ok=True)
MODEL = f"{WS}/models/Qwen3-0.6B-Q4_K_M.gguf"
GGML = f"{WS}/tools/llama.cpp-prebuilt/llama-b13368"
TARBALL = f"{WS}/tools/llama.cpp-prebuilt/llama-b13368-bin-ubuntu-x64.tar.gz"
HDRS = f"{WS}/llama.cpp-b13368"
PROMPTS = [l.rstrip("\n") for l in open(f"{HERE}/prompts.txt") if l.strip()]
GEN = 64
PINS = {MODEL: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        TARBALL: "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def run(cmd, tag, env=None, cwd=None):
    t0 = time.time(); e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, capture_output=True, text=True, env=e, cwd=cwd)
    open(f"{HERE}/{tag}.txt", "w").write(r.stdout)
    err = r.stderr
    if tag.startswith("greedy_C"):
        err = "\n".join(l for l in err.splitlines() if "loaded CPU backend" in l) + "\n"
    if err.strip(): open(f"{HERE}/{tag}.stderr.txt", "w").write(err)
    print(f"{tag} rc={r.returncode} wall={time.time()-t0:.1f}s load={open('/proc/loadavg').read().split()[0]}", flush=True)
    assert r.returncode == 0, (tag, r.stderr[-2000:])
    return r.stdout

meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "loadavg_start": open("/proc/loadavg").read().split()[:3], "pins": {}, "gen": GEN}
for p, want in PINS.items():
    got = sha(p); meta["pins"][os.path.basename(p)] = got
    assert got == want, (p, got, want)
print("pins ok", flush=True)

RATTLE = f"{WS}/openrattle-01736db1/rattle"
exe = f"{OUT}/engine_A_kvauto"
if os.path.exists(exe) and os.path.exists(f"{HERE}/build_A_kvauto.stderr.txt"):
    print("build_A_kvauto cached-reuse", flush=True)
else:
  run([f"{RATTLE}/build/rattle", "build", "--unproved", "-O3", "--threads", "2",
     "--crate-name", "engine_A_kvauto", "--output", exe,
     "--library-crates", "core,os,access,heap,global,alloc,std,mapped",
     "core=library/core/src/lib.rt", "os=library/os/src/lib.rt,core",
     "access=library/access/src/lib.rt,core,os",
     "heap=library/heap/src/lib.rt,core,access,os",
     "global=library/global/src/lib.rt,core",
     "alloc=library/alloc/src/lib.rt,core,global",
     "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
     "mapped=library/mapped/src/lib.rt,core",
     f"engine_A_kvauto={ROOT}/engine-v19-kvauto/engine.rt,core,std,mapped"],
    "build_A_kvauto", cwd=RATTLE)
meta["A"] = {"sha256": sha(exe), "bytes": os.path.getsize(exe),
             "simplify_notes": open(f"{HERE}/build_A_kvauto.stderr.txt").read().count("simplify")}
run(["g++", "-O2", "-std=c++17", f"-I{HDRS}/include", f"-I{HDRS}/ggml/include",
     f"{HERE}/llref.cpp", f"-L{GGML}", "-lllama", "-lggml", "-lggml-base",
     f"-Wl,-rpath,{GGML}", "-o", f"{OUT}/llref"], "build_llref")
meta["llref_sha256"] = sha(f"{OUT}/llref")

A, C = exe, f"{OUT}/llref"
def cached(tag):
    # resume support: first attempt SIGTERM'd under parallel-wave load after
    # p0-p3 all arms; reuse complete raw outputs, rerun only missing legs
    p = f"{HERE}/{tag}.txt"
    if os.path.exists(p):
        t = open(p).read()
        if len(re.findall(r"^gen \d+ \d+$", t, re.M)) == GEN or "^gen_ids" in t or re.search(r"^gen_ids [\d,]+$", t, re.M):
            print(f"{tag} cached-reuse", flush=True); return t
    return None
def eng(args, tag):
    return cached(tag) or run(["taskset", "-c", "3", A, MODEL] + args, tag)
def ggml(args, tag, kvf32=False):
    return cached(tag) or run(["taskset", "-c", "3", C, MODEL] + args, tag,
               env={"LLAMA_LIBDIR": GGML, **({"KVF32": "1", "NOFA": "1"} if kvf32 else {})})
def parse_eng(t):
    ids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    return ids, [int(x) for x in re.findall(r"^gen \d+ (\d+)$", t, re.M)]
def parse_ggml(t):
    ids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    gen = [int(x) for x in re.search(r"^gen_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    gaps = [float(x) for x in re.search(r"^gaps ([\d.,]+)$", t, re.M).group(1).split(",")]
    return ids, gen, gaps
def gsha(g): return hashlib.sha256(",".join(map(str, g)).encode()).hexdigest()[:12]
def prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
    return i

rows = []
for i, p in enumerate(PROMPTS):
    a_ids, a_gen = parse_eng(eng(["--raw", "--prompt", p, "--gen", str(GEN), "--temp", "0"], f"greedy_A_p{i}"))
    a16_ids, a16_gen = parse_eng(eng(["--raw", "--prompt", p, "--gen", str(GEN), "--temp", "0", "--kv", "f16"], f"greedy_A16_p{i}"))
    row = {"i": i, "prompt": p, "prompt_ids": a_ids, "A_gen": a_gen, "A_gen_sha": gsha(a_gen),
           "A16_gen_sha": gsha(a16_gen), "A16_prefix": prefix(a_gen, a16_gen),
           "ids_eq_A16": a16_ids == a_ids}
    gens = {}
    for ck, kv in (("C_default", False), ("C_kvf32", True)):
        c_ids, c_gen, gaps = parse_ggml(ggml(["greedy", str(GEN), p], f"greedy_{ck}_p{i}", kvf32=kv))
        gens[ck] = c_gen; pre = prefix(a_gen, c_gen)
        row[ck] = {"ids_eq": c_ids == a_ids, "gen_sha": gsha(c_gen), "common_prefix": pre,
                   "first_divergence": None if pre == GEN else
                   {"pos": pre, "ours": a_gen[pre], "ggml": c_gen[pre], "ggml_top2_gap": gaps[pre]}}
    row["C_vs_C32_prefix"] = prefix(gens["C_default"], gens["C_kvf32"])
    rows.append(row); print(json.dumps({k: v for k, v in row.items() if k != "A_gen"}), flush=True)

# determinism repeat + s429 anchor check
repeat = {}
for i in (0, 5):
    _, g = parse_eng(eng(["--raw", "--prompt", PROMPTS[i], "--gen", str(GEN), "--temp", "0"], f"greedy_A_repeat_p{i}"))
    repeat[f"p{i}"] = (g == rows[i]["A_gen"])
anchors = {}
for i in (0, 1, 2):
    t = open(f"{ROOT}/bench-s429-ggml-diff/greedy_A_p{i}.txt").read()
    _, g429 = parse_eng(t)
    anchors[f"p{i}"] = {"A_first64_eq_s429": rows[i]["A_gen"] == g429[:GEN],
                        "C_default_prefix": rows[i]["C_default"]["common_prefix"],
                        "C_kvf32_prefix": rows[i]["C_kvf32"]["common_prefix"]}

def agg(ck):
    pres = [r[ck]["common_prefix"] for r in rows]
    divs = [r[ck]["first_divergence"] for r in rows if r[ck]["first_divergence"]]
    return {"prefixes": pres, "median_prefix": statistics.median(pres),
            "full_matches": sum(1 for x in pres if x == GEN),
            "first_token_agree": sum(1 for x in pres if x >= 1),
            "max_div_gap": max((d["ggml_top2_gap"] for d in divs), default=None),
            "div_gaps": [d["ggml_top2_gap"] for d in divs]}
summary = {
  "ids_equal_all_arms": all(r["ids_eq_A16"] and r["C_default"]["ids_eq"] and r["C_kvf32"]["ids_eq"] for r in rows),
  "C_default": agg("C_default"), "C_kvf32": agg("C_kvf32"),
  "C_vs_C32_diverge_count": sum(1 for r in rows if r["C_vs_C32_prefix"] < GEN),
  "C_vs_C32_prefixes": [r["C_vs_C32_prefix"] for r in rows],
  "A16_identical_count": sum(1 for r in rows if r["A16_prefix"] == GEN),
  "A16_prefixes": [r["A16_prefix"] for r in rows],
  "repeat_identical": repeat, "anchors": anchors}
meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
json.dump({"meta": meta, "summary": summary,
           "rows": [{k: v for k, v in r.items() if k != "A_gen"} for r in rows]},
          open(f"{HERE}/results.json", "w"), indent=1)
lines = [f"[VM t1] s516 gen{GEN} 16 prompts ids_equal_all={summary['ids_equal_all_arms']}",
         f"[VM t1] A vs C_default median_prefix={summary['C_default']['median_prefix']} full={summary['C_default']['full_matches']}/16 first_tok={summary['C_default']['first_token_agree']}/16 max_div_gap={summary['C_default']['max_div_gap']}",
         f"[VM t1] A vs C_kvf32 median_prefix={summary['C_kvf32']['median_prefix']} full={summary['C_kvf32']['full_matches']}/16 first_tok={summary['C_kvf32']['first_token_agree']}/16 max_div_gap={summary['C_kvf32']['max_div_gap']}",
         f"[VM t1] C vs C32 diverge={summary['C_vs_C32_diverge_count']}/16 A16 identical={summary['A16_identical_count']}/16 repeat={repeat} anchors={anchors}"]
open(f"{HERE}/summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
