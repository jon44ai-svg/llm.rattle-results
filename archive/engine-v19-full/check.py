#!/usr/bin/env python3
"""s222 gates: engine-v19-full (topk+guards+parload) vs v17.

pp128/gen128 gen_sha 6f9867799d6f at --load-threads 1/2/4
(weights identical modulo load_threads), Paris auto-threads,
seeded temp/top-k ids identical to fresh v17 (3 configs +
k=1 edge) at --load-threads 2. Guard cases: test_guards.py.
Identity gates are contention-proof; no speed claim.
Bins in /tmp/s222 (build.sh). [VM t1/t2/t4 load]
"""
import hashlib
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.environ.get("V17", "/tmp/s222/engine_v17_ref")
FULL = os.environ.get("V19", "/tmp/s222/engine_v19full")


def run(exe, cpus, args):
    p = subprocess.run(["taskset", "-c", cpus, exe, MODEL] + args,
                       capture_output=True, text=True)
    assert p.returncode == 0, (exe, args, p.stdout[-500:], p.stderr[-300:])
    gen = [ln.split()[2] for ln in p.stdout.splitlines()
           if ln.startswith("gen ")]
    w = re.search(r"weights mode=\S+(?: load_threads=(\d+))? "
                  r"q4_tensors=(\d+) q6_tensors=(\d+) fallback=(\d+) "
                  r"orig_bytes=(\d+) repacked_bytes=(\d+)", p.stdout)
    text = p.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    return gen, (w.groups() if w else None), text


def sha(gen):
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]


def main():
    print(f"loadavg={os.getloadavg()} [VM t1/t2/t4 load]", flush=True)
    csv = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    want = None
    for t in (1, 2, 4):
        gen, w, _ = run(FULL, "3,1,2,0", ["--ids", csv, "--gen", "128",
                                           "--load-threads", str(t)])
        print(f"pp128/gen128 load_threads={t} gen_sha={sha(gen)} "
              f"weights={w}", flush=True)
        assert sha(gen) == "6f9867799d6f"
        assert w[0] == str(t)
        want = w[1:] if want is None else want
        assert w[1:] == want
    _, w, text = run(FULL, "3,1,2,0", ["--gen", "20"])
    print(f"paris auto-threads text={text!r} weights={w}", flush=True)
    assert "Paris" in text
    for temp, k, seed in [(0.7, 20, 42), (0.7, 40, 7),
                          (1.0, 5, 123), (0.9, 1, 99)]:
        args = ["--gen", "24", "--temp", str(temp), "--top-k", str(k),
                "--seed", str(seed),
                "--prompt", "Explain gravity in one sentence."]
        a, _, _ = run(V17, "3", args)
        b, _, _ = run(FULL, "3,1", args + ["--load-threads", "2"])
        print(f"seeded temp={temp} k={k} seed={seed} sha={sha(b)} "
              f"ids_identical={a == b}", flush=True)
        assert a == b
    print("ALL GATES PASS", flush=True)


if __name__ == "__main__":
    main()
