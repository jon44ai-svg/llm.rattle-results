#!/usr/bin/env python3
"""s252 gates: full-combine exact both --kv modes [VM t1/t2/t4 load].

Binary from build.sh (/tmp/s252). --score Gettysburg lines +
summary byte-identical to v17 (f32) and s188 kvf16 (f16);
pp128/gen128 gen_sha 6f9867799d6f / 4a9dee8c4031 at
--load-threads 1/2/4 both modes; Paris both modes; bad --kv
rejected. Identity gates contention-proof, no speed claim.
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
EXE = os.environ.get("V19", "/tmp/s252/engine_v19fullcombine")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CPUS = {1: "3", 2: "3,1", 4: "3,1,2,0"}
fails = []


def run(args, threads=1, expect_rc=0):
    p = subprocess.run(["taskset", "-c", CPUS[threads], EXE, MODEL]
                       + args, capture_output=True, text=True,
                       timeout=1800)
    if p.returncode != expect_rc:
        fails.append(f"{args}: rc {p.returncode} != {expect_rc}\n"
                     + p.stdout[-1000:] + p.stderr[-1000:])
    return p


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}",
          flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


def score_lines(out):
    return [ln for ln in out.splitlines()
            if ln.startswith(("score ", "ppl "))]


print(f"loadavg={os.getloadavg()} [VM t1/t2/t4 load]", flush=True)
text = open(os.path.join(ROOT, "bench-perplexity",
                         "text.txt")).read().rstrip("\n")
for label, extra, ref in (
        ("f32", [], "bench-perplexity/result.txt"),
        ("f16", ["--kv", "f16"], "perf-kvf16-gate/ppl_kvf16.txt")):
    mine = score_lines(run(["--raw", "--prompt", text, "--score",
                            "--load-threads", "2"] + extra,
                           threads=2).stdout)
    theirs = score_lines(open(os.path.join(ROOT, ref)).read())
    gate(f"score {label} byte-identical", mine == theirs,
         f"lines={len(mine)}/{len(theirs)} {mine[-1] if mine else ''}")

csv = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
for kv, expect in (("f32", "6f9867799d6f"),
                   ("f16", "4a9dee8c4031")):
    for t in (1, 2, 4):
        args = ["--ids", csv, "--gen", "128",
                "--load-threads", str(t)]
        if kv == "f16" or t != 1:
            args += ["--kv", kv]  # t1/f32 is the bare default
        out = run(args, threads=t).stdout
        gen = [ln.split()[2] for ln in out.splitlines()
               if ln.startswith("gen ")]
        sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
        gate(f"gen kv={kv} lt={t}", sha == expect, sha)

paris = ["--prompt", "What is the capital of France?",
         "--gen", "32", "--load-threads", "2"]
for label, extra in (("default", []), ("f16", ["--kv", "f16"])):
    out = run(paris + extra, threads=2).stdout
    gate(f"paris {label}", "Paris" in out)
p = run(paris + ["--kv", "q8"], threads=2, expect_rc=1)
gate("bad --kv rejected", 'bad --kv "q8" (f32|f16)'
     in (p.stdout + p.stderr))

if fails:
    print("\nFAILURES:")
    for f in fails:
        print("-", f)
    sys.exit(1)
print("\nALL GATES PASS")
