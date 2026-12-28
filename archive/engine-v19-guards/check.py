#!/usr/bin/env python3
"""s217 gates: v19-guards (v19-topk stack + s208 P0 guards) vs fresh-built v17 [VM t1].

Paris greedy, pp128/gen128 greedy gen_sha == 6f9867799d6f,
seeded temp/top-k gen ids identical to v17 (3 prompts x
3 configs gen24; edge k=1 / k=300 fallback / k=0 full
softmax gen16; --debug top5+gen identical at k=3, which
exercises sel_k=max(k,5) top5 fill). V17 env = baseline
binary (default HERE/engine_v17_ref).
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V17 = os.environ.get("V17", "/tmp/s217/engine_v17_ref")
V18 = os.environ.get("V19", "/tmp/s217/engine_v19guards")
CPU = os.environ.get("CPU", "3")


def run(exe, args):
    cmd = ["taskset", "-c", CPU, exe, MODEL] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, (cmd, p.returncode, p.stdout[-500:])
    gen = [ln.split()[2] for ln in p.stdout.splitlines()
           if ln.startswith("gen ")]
    top5 = [ln for ln in p.stdout.splitlines()
            if ln.startswith("top5 ")]
    text = p.stdout.split("text_begin\n")[1].split("\ntext_end")[0]
    return gen, top5, text


def sha(gen):
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]


def pair(label, args, want_sha=None):
    g17, t17, x17 = run(V17, args)
    g18, t18, x18 = run(V18, args)
    ok = g17 == g18 and t17 == t18
    print(f"{label}: gen_n={len(g18)} sha={sha(g18)} "
          f"ids_identical={g17 == g18} top5_identical={t17 == t18}",
          flush=True)
    assert ok, (label, g17, g18)
    if want_sha:
        assert sha(g18) == want_sha, (label, sha(g18))
    return x18


def main():
    print(f"loadavg={os.getloadavg()} cpu={CPU} [VM t1]", flush=True)
    text = pair("paris greedy gen20", ["--gen", "20"])
    print(f"paris text: {text!r}", flush=True)
    assert "Paris" in text
    csv = ",".join(open(os.path.join(
        HERE, "..", "engine-v17", "ids_pp128.txt")).read().split())
    pair("pp128 gen128 greedy", ["--ids", csv, "--gen", "128"],
         want_sha="6f9867799d6f")
    prompts = [None,
               "Explain gravity in one sentence.",
               "Write a haiku about autumn leaves."]
    configs = [(0.7, 20, 42), (0.7, 40, 7), (1.0, 5, 123)]
    for pi, prompt in enumerate(prompts):
        for temp, k, seed in configs:
            args = ["--gen", "24", "--temp", str(temp),
                    "--top-k", str(k), "--seed", str(seed)]
            if prompt:
                args += ["--prompt", prompt]
            pair(f"prompt{pi} temp={temp} k={k} seed={seed}", args)
    for temp, k, seed in [(0.9, 1, 99), (0.7, 300, 42), (0.7, 0, 42)]:
        pair(f"edge temp={temp} k={k} seed={seed}",
             ["--gen", "16", "--temp", str(temp),
              "--top-k", str(k), "--seed", str(seed)])
    pair("debug temp=0.7 k=3 seed=42 gen8",
         ["--gen", "8", "--temp", "0.7", "--top-k", "3",
          "--seed", "42", "--debug"])
    print("ALL GATES PASS", flush=True)


if __name__ == "__main__":
    main()
