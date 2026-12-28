#!/usr/bin/env python3
"""s429: A kvauto / B v19 / C ggml b13368 (local, no download) ppl+greedy diffs [VM t1].
Hypotheses pre-registered in README.md (committed before this run)."""
import hashlib, json, math, os, re, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WS = os.path.expanduser("~/workspace"); OUT = "/tmp/s429"; os.makedirs(OUT, exist_ok=True)
MODEL = f"{WS}/models/Qwen3-0.6B-Q4_K_M.gguf"
GGML = f"{WS}/tools/llama.cpp-prebuilt/llama-b13368"
TARBALL = f"{WS}/tools/llama.cpp-prebuilt/llama-b13368-bin-ubuntu-x64.tar.gz"
HDRS = f"{WS}/llama.cpp-b13368"
TEXT = f"{ROOT}/bench-perplexity/text.txt"
PROMPTS = [l.rstrip("\n") for l in open(f"{ROOT}/bench-llama-match/prompts.txt") if l.strip()]
PINS = {MODEL: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        TARBALL: "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83",
        TEXT: "9e3902db6c85b822bf9929758428036395ad4ea680f56a2faffc60b5f2fe4520"}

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
    if "ggml" in tag or tag.startswith("greedy_C"):  # keep backend evidence, drop 200KB load spam
        err = "\n".join(l for l in err.splitlines() if "loaded CPU backend" in l) + "\n"
    if err.strip(): open(f"{HERE}/{tag}.stderr.txt", "w").write(err)
    print(f"{tag} rc={r.returncode} wall={time.time()-t0:.1f}s load={open('/proc/loadavg').read().split()[0]}", flush=True)
    assert r.returncode == 0, (tag, r.stderr[-2000:])
    return r.stdout

meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
        "loadavg_start": open("/proc/loadavg").read().split()[:3], "pins": {}}
for p, want in PINS.items():
    got = sha(p); meta["pins"][os.path.basename(p)] = got
    assert got == want, (p, got, want)
print("pins ok", flush=True)

# --- build A/B from committed engine.rt (no transform rerun, no engine-dir writes)
RATTLE = f"{WS}/openrattle-01736db1/rattle"
for name, src in [("A_kvauto", f"{ROOT}/engine-v19-kvauto/engine.rt"),
                  ("B_v19", f"{ROOT}/engine-v19/engine.rt")]:
    exe = f"{OUT}/engine_{name}"
    cmd = [f"{RATTLE}/build/rattle", "build", "--unproved", "-O3", "--threads", "2",
           "--crate-name", f"engine_{name}", "--output", exe,
           "--library-crates", "core,os,access,heap,global,alloc,std,mapped",
           "core=library/core/src/lib.rt", "os=library/os/src/lib.rt,core",
           "access=library/access/src/lib.rt,core,os",
           "heap=library/heap/src/lib.rt,core,access,os",
           "global=library/global/src/lib.rt,core",
           "alloc=library/alloc/src/lib.rt,core,global",
           "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
           "mapped=library/mapped/src/lib.rt,core",
           f"engine_{name}={src},core,std,mapped"]
    run(cmd, f"build_{name}", cwd=RATTLE)
    meta[name] = {"sha256": sha(exe), "bytes": os.path.getsize(exe),
                  "simplify_notes": open(f"{HERE}/build_{name}.stderr.txt").read().count("simplify")}
# --- build ggml harness against local b13368
run(["g++", "-O2", "-std=c++17", f"-I{HDRS}/include", f"-I{HDRS}/ggml/include",
     f"{HERE}/llref.cpp", f"-L{GGML}", "-lllama", "-lggml", "-lggml-base",
     f"-Wl,-rpath,{GGML}", "-o", f"{OUT}/llref"], "build_llref")
meta["llref_sha256"] = sha(f"{OUT}/llref")

stripped = open(TEXT).read().rstrip("\n")
open(f"{OUT}/gettysburg-stripped.txt", "w").write(stripped)
A, B, C = f"{OUT}/engine_A_kvauto", f"{OUT}/engine_B_v19", f"{OUT}/llref"
def eng(exe, args, tag): return run(["taskset", "-c", "3", exe, MODEL] + args, tag)
def ggml(args, tag, kvf32=False):
    return run(["taskset", "-c", "3", C, MODEL] + args, tag,
               env={"LLAMA_LIBDIR": GGML, **({"KVF32": "1", "NOFA": "1"} if kvf32 else {})})

# --- ppl leg
ppl_out = {
 "A_f32": eng(A, ["--raw", "--prompt", stripped, "--score"], "ppl_A_kvauto_f32"),
 "A_f16": eng(A, ["--raw", "--prompt", stripped, "--score", "--kv", "f16"], "ppl_A_kvauto_f16"),
 "C_default": ggml(["score", f"{OUT}/gettysburg-stripped.txt"], "ppl_C_ggml_default"),
 "C_kvf32": ggml(["score", f"{OUT}/gettysburg-stripped.txt"], "ppl_C_ggml_kvf32", kvf32=True),
}
def parse_score(t):
    ids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    rows = [(int(a), float(b), int(c)) for a, b, c in
            re.findall(r"^score pos=(\d+)(?: tok=\d+ target=\d+)? nll=([\d.]+) top1=(\d+)$", t, re.M)]
    m = re.search(r"^ppl tokens_scored=(\d+) mean_nll=([\d.]+) ppl=([\d.]+) top1=(\d+)/(\d+)$", t, re.M)
    return {"ids": ids, "rows": rows, "scored": int(m.group(1)), "mean_nll": float(m.group(2)),
            "ppl": float(m.group(3)), "top1": int(m.group(4))}
ppl = {k: parse_score(v) for k, v in ppl_out.items()}
ref_lines = [l for l in open(f"{ROOT}/bench-perplexity/result.txt").read().splitlines()
             if l.startswith(("score ", "ppl "))]
a_lines = [l for l in ppl_out["A_f32"].splitlines() if l.startswith(("score ", "ppl "))]
ppl_summary = {k: {kk: v[kk] for kk in ("scored", "mean_nll", "ppl", "top1")} for k, v in ppl.items()}
ppl_summary["A_f32_score_lines_identical_to_s83"] = (a_lines == ref_lines)
ppl_summary["ids_equal_A_C"] = ppl["A_f32"]["ids"] == ppl["C_default"]["ids"] == ppl["C_kvf32"]["ids"]
for ck in ("C_default", "C_kvf32"):
    d = [abs(a[1] - c[1]) for a, c in zip(ppl["A_f32"]["rows"], ppl[ck]["rows"])]
    agree = sum(1 for a, c in zip(ppl["A_f32"]["rows"], ppl[ck]["rows"]) if a[2] == c[2])
    ppl_summary[f"A_vs_{ck}"] = {"max_abs_dnll": round(max(d), 4), "mean_abs_dnll": round(sum(d)/len(d), 4),
                                 "top1_agree": f"{agree}/{len(d)}", "dppl": round(ppl["A_f32"]["ppl"] - ppl[ck]["ppl"], 4)}

# --- greedy leg
def parse_eng_gen(t):
    ids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    gen = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", t, re.M)]
    return ids, gen
def parse_ggml_gen(t):
    ids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    gen = [int(x) for x in re.search(r"^gen_ids ([\d,]+)$", t, re.M).group(1).split(",")]
    gaps = [float(x) for x in re.search(r"^gaps ([\d.,]+)$", t, re.M).group(1).split(",")]
    return ids, gen, gaps
def gsha(gen): return hashlib.sha256(",".join(map(str, gen)).encode()).hexdigest()[:12]
def prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
    return i
greedy = []
for i, p in enumerate(PROMPTS):
    a_ids, a_gen = parse_eng_gen(eng(A, ["--raw", "--prompt", p, "--gen", "128", "--temp", "0"], f"greedy_A_p{i}"))
    b_ids, b_gen = parse_eng_gen(eng(B, ["--raw", "--prompt", p, "--gen", "128", "--temp", "0"], f"greedy_B_p{i}"))
    row = {"prompt": p, "prompt_ids": a_ids, "A_gen_sha": gsha(a_gen), "B_gen_sha": gsha(b_gen),
           "A_eq_B": a_gen == b_gen, "ids_eq_B": a_ids == b_ids}
    for ck, kv in (("C_default", False), ("C_kvf32", True)):
        c_ids, c_gen, gaps = parse_ggml_gen(ggml(["greedy", "128", p], f"greedy_{ck}_p{i}", kvf32=kv))
        pre = prefix(a_gen, c_gen)
        row[ck] = {"ids_eq": c_ids == a_ids, "gen_sha": gsha(c_gen), "common_prefix": pre,
                   "first_divergence": None if pre == 128 else
                   {"pos": pre, "ours": a_gen[pre], "ggml": c_gen[pre], "ggml_top2_gap": gaps[pre]}}
    greedy.append(row); print(json.dumps(row), flush=True)

meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
res = {"meta": meta, "ppl": ppl_summary, "greedy": greedy}
json.dump(res, open(f"{HERE}/results.json", "w"), indent=1)
lines = [f"[VM t1] ppl {k}: {v}" for k, v in ppl_summary.items()]
lines += [f"[VM t1] greedy p{i} A={r['A_gen_sha']} B={r['B_gen_sha']} A_eq_B={r['A_eq_B']} "
          f"C_default prefix={r['C_default']['common_prefix']} C_kvf32 prefix={r['C_kvf32']['common_prefix']}"
          for i, r in enumerate(greedy)]
open(f"{HERE}/summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
