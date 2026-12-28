#!/usr/bin/env python3
"""s247 gates [VM t1]: full-kvflag+score exact both --kv modes.

Builds to /tmp/s247, scores Gettysburg default (f32) and
--kv f16, compares every per-token `score` line + ppl summary
byte-for-byte with v17 (bench-perplexity/result.txt) and s188
kvf16 (perf-kvf16-gate/ppl_kvf16.txt), and checks pp128/gen128
gen_sha without --score in both modes. Identity gates are
contention-proof; wall times are not speed claims.
"""
import hashlib
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
EXE = "/tmp/s247/engine_v19fullkvflagscore"


def build():
    os.makedirs("/tmp/s247", exist_ok=True)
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
           "--threads", "2", "--crate-name", "engine_v19fullkvflagscore",
           "--output", EXE, "--library-crates",
           "core,os,access,heap,global,alloc,std,mapped"] + libs + [
           f"engine_v19fullkvflagscore={HERE}/engine.rt,core,std,mapped"]
    p = subprocess.run(cmd, cwd=rattle, capture_output=True, text=True)
    notes = [ln for ln in (p.stdout + p.stderr).splitlines()
             if "simplify" in ln]
    print(f"build rc={p.returncode} simplify_notes={len(notes)} "
          f"binary_bytes={os.path.getsize(EXE) if p.returncode == 0 else 0}")
    for ln in notes:
        print(" ", ln.strip())
    # One known note: attn_head_prefill_simd_f16 (s149/s192/s228/s234).
    assert p.returncode == 0 and len(notes) == 1, p.stdout[-500:]


def run(args):
    p = subprocess.run(["taskset", "-c", "3", EXE, MODEL] + args,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-500:] + p.stderr[-500:]
    return p.stdout


def score_lines(out):
    return [ln for ln in out.splitlines()
            if ln.startswith(("score ", "ppl "))]


def main():
    print(f"loadavg={os.getloadavg()} [VM t1]", flush=True)
    build()
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    for label, extra, ref_path in (
            ("f32", [], "bench-perplexity/result.txt"),
            ("f16", ["--kv", "f16"], "perf-kvf16-gate/ppl_kvf16.txt")):
        mine = score_lines(run(
            ["--raw", "--prompt", text, "--score",
             "--load-threads", "1"] + extra))
        theirs = score_lines(open(os.path.join(ROOT, ref_path)).read())
        print(f"{label} score_lines mine={len(mine)} "
              f"ref={len(theirs)} identical={mine == theirs}")
        print(mine[-1])
        assert mine == theirs
    csv = ",".join(open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split())
    for label, extra, expect in (
            ("f32", [], "6f9867799d6f"),
            ("f16", ["--kv", "f16"], "4a9dee8c4031")):
        out = run(["--ids", csv, "--gen", "128",
                   "--load-threads", "1"] + extra)
        gen = [ln.split()[2] for ln in out.splitlines()
               if ln.startswith("gen ")]
        sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
        print(f"{label} pp128/gen128 gen_sha={sha} (expect {expect})")
        assert sha == expect
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
