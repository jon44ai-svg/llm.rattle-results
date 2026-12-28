#!/usr/bin/env python3
"""s224 gates [VM t1]: v19-topk+score exact vs v17.

Builds to /tmp/s224, scores Gettysburg, compares every
per-token `score` line and the ppl summary byte-for-byte with
bench-perplexity/result.txt (v17), and checks pp128/gen128
gen_sha without --score.
"""
import hashlib
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = "/tmp/s224/engine_v19ppl"


def build():
    subprocess.run(["python3", os.path.join(HERE, "transform.py")],
                   check=True)
    rattle = os.path.expanduser("~/workspace/openrattle-01736db1/rattle")
    libs = ("core=library/core/src/lib.rt "
            "os=library/os/src/lib.rt,core "
            "access=library/access/src/lib.rt,core,os "
            "heap=library/heap/src/lib.rt,core,access,os "
            "global=library/global/src/lib.rt,core "
            "alloc=library/alloc/src/lib.rt,core,global "
            "std=library/std/src/lib.rt,core,access,alloc,global,heap,os "
            "mapped=library/mapped/src/lib.rt,core").split()
    cmd = ["build/rattle", "build", "--unproved", "-O3",
           "--threads", "2", "--crate-name", "engine_v19ppl",
           "--output", EXE, "--library-crates",
           "core,os,access,heap,global,alloc,std,mapped"] + libs + [
           f"engine_v19ppl={HERE}/engine.rt,core,std,mapped"]
    p = subprocess.run(cmd, cwd=rattle, capture_output=True, text=True)
    notes = [ln for ln in (p.stdout + p.stderr).splitlines()
             if "simplify" in ln]
    print(f"build rc={p.returncode} simplify_notes={len(notes)}")
    assert p.returncode == 0 and not notes, p.stdout[-500:]


def run(args):
    p = subprocess.run(["taskset", "-c", "3", EXE, MODEL] + args,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-500:] + p.stderr[-500:]
    return p.stdout


def main():
    print(f"loadavg={os.getloadavg()} [VM t1]", flush=True)
    build()
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    out = run(["--raw", "--prompt", text, "--score"])
    ref = open(os.path.join(ROOT, "bench-perplexity",
                            "result.txt")).read()
    mine = [ln for ln in out.splitlines()
            if ln.startswith(("score ", "ppl "))]
    theirs = [ln for ln in ref.splitlines()
              if ln.startswith(("score ", "ppl "))]
    print(f"score_lines mine={len(mine)} v17={len(theirs)} "
          f"identical={mine == theirs}")
    print(mine[-1])
    assert mine == theirs
    csv = ",".join(open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split())
    out = run(["--ids", csv, "--gen", "128"])
    gen = [ln.split()[2] for ln in out.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    print(f"pp128/gen128 gen_sha={sha} (expect 6f9867799d6f)")
    assert sha == "6f9867799d6f"
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
