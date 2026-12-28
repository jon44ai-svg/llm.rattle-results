#!/usr/bin/env python3
"""s192 gates: engine-v19-kvf16 vs engine-v18-kvf16 alone [VM t1].

The five non-KV stages are bit/seeded-identical to v17, so the
stack must produce ids identical to kvf16-alone everywhere
(Paris, pp128/gen128 sha 4a9dee8c4031 per s149, seeded
temp/top-k, --debug top5). PPL spot check: stack s188's
--score extraction onto this engine.rt, build to /tmp, score
bench-perplexity Gettysburg; expect s188 kvf16 ppl 21.9530.
Binaries in /tmp/s192 (build.sh + kvf16-alone build).
"""
import hashlib
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
NEW = "/tmp/s192/engine_v19kv"
KV = "/tmp/s192/engine_kvf16"


def run(exe, args):
    p = subprocess.run(["taskset", "-c", "3", exe, MODEL] + args,
                       capture_output=True, text=True)
    assert p.returncode == 0, (exe, args, p.stdout[-500:])
    gen = [ln.split()[2] for ln in p.stdout.splitlines()
           if ln.startswith("gen ")]
    top5 = [ln for ln in p.stdout.splitlines()
            if ln.startswith("top5 ")]
    text = p.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    return gen, top5, text, p.stdout


def sha(gen):
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]


def pair(label, args, want_sha=None):
    g0, t0, _, _ = run(KV, args)
    g1, t1, x1, _ = run(NEW, args)
    print(f"{label}: gen_n={len(g1)} sha={sha(g1)} "
          f"ids_identical_vs_kvf16={g0 == g1} "
          f"top5_identical={t0 == t1}", flush=True)
    assert g0 == g1 and t0 == t1, label
    if want_sha:
        assert sha(g1) == want_sha, (label, sha(g1))
    return x1


def ppl_spot():
    spec = importlib.util.spec_from_file_location(
        "kvf16_gate", os.path.join(ROOT, "perf-kvf16-gate",
                                   "transform.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # rewrites its own engine.rt
    src = open(os.path.join(HERE, "engine.rt")).read()
    for old, new, what in mod.substitutions():
        assert src.count(old) == 1, (what, src.count(old))
        src = src.replace(old, new)
    # Stack interaction: fused argmax (s153) skips logits, which
    # --score needs; disable it under score like --debug does.
    old = "let fused = temp <= 0.0 && !debug"
    assert src.count(old) == 2, src.count(old)
    src = src.replace(old, old + " && !score")
    open("/tmp/s192/engine_score.rt", "w").write(src)
    rattle = os.path.expanduser(
        "~/workspace/openrattle-01736db1/rattle")
    libs = ("core=library/core/src/lib.rt "
            "os=library/os/src/lib.rt,core "
            "access=library/access/src/lib.rt,core,os "
            "heap=library/heap/src/lib.rt,core,access,os "
            "global=library/global/src/lib.rt,core "
            "alloc=library/alloc/src/lib.rt,core,global "
            "std=library/std/src/lib.rt,core,access,alloc,global,heap,os "
            "mapped=library/mapped/src/lib.rt,core").split()
    cmd = ["build/rattle", "build", "--unproved", "-O3",
           "--threads", "2", "--crate-name", "engine_score",
           "--output", "/tmp/s192/engine_score",
           "--library-crates",
           "core,os,access,heap,global,alloc,std,mapped"] + libs + [
           "engine_score=/tmp/s192/engine_score.rt,core,std,mapped"]
    p = subprocess.run(cmd, cwd=rattle, capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stdout[-500:] + p.stderr[-500:]
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    _, _, _, out = run("/tmp/s192/engine_score",
                       ["--raw", "--prompt", text, "--score"])
    line = [ln for ln in out.splitlines() if ln.startswith("ppl ")]
    print(f"ppl spot: {line} (s188 kvf16 expect 21.9530)",
          flush=True)
    assert line and "ppl=21.9530" in line[0], line


def main():
    print(f"loadavg={os.getloadavg()} [VM t1]", flush=True)
    text = pair("paris greedy gen20", ["--gen", "20"])
    print(f"paris text: {text!r}", flush=True)
    assert "Paris" in text
    csv = ",".join(open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split())
    pair("pp128 gen128 greedy", ["--ids", csv, "--gen", "128"],
         want_sha="4a9dee8c4031")
    for temp, k, seed in [(0.7, 20, 42), (0.7, 40, 7),
                          (1.0, 5, 123)]:
        pair(f"seeded t{temp} k{k} s{seed}",
             ["--gen", "24", "--temp", str(temp),
              "--top-k", str(k), "--seed", str(seed)])
    pair("pp128 seeded t0.7 k40 gen64",
         ["--ids", csv, "--gen", "64", "--temp", "0.7",
          "--top-k", "40", "--seed", "42"])
    pair("debug k3", ["--gen", "8", "--temp", "0.7",
                      "--top-k", "3", "--seed", "42", "--debug"])
    ppl_spot()
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
