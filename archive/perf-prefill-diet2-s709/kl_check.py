#!/usr/bin/env python3
"""s709 KL parity: candidate vs shipped residue, s685 dump shape.

Builds full-logits --score dump variants of shipped
engine-v20-residue and the s709 candidate (transform.py) in
/tmp/s709-kl, runs both [VM t1 taskset -c 3, --vnni auto,
alice ids pos16..47], reports KL both directions, max
|logprob diff|, top1 agreement, top4 KL share (DEAD #30).
Exact candidate => KL 0.0 / bitwise logits at print precision.
"""
import ast
import math
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ast.literal_eval((ROOT / "archive/quality-kl/ggml_ids.txt").read_text())
POS = list(range(16, 48))
ANCHOR = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""


def dump_rt(src_text):
    assert src_text.count(ANCHOR) == 1, "kl anchor drift"
    fmt16 = " ".join(["{:.6}"] * 16)
    args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
    dump = ANCHOR + f"""                // s709 KL parity: full raw logits pos 16..47.
                if pos >= 16 && pos <= 47 {{
                    println!("klpos pos={{}} lse={{:.6}} mx={{:.6}} vocab={{}}",
                             pos, mx + denom.ln(), mx, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
"""
    return src_text.replace(ANCHOR, dump)


def build(name, rt_text):
    src = pathlib.Path(f"/tmp/s709-kl/{name}-src")
    out = pathlib.Path(f"/tmp/s709-kl/out-{name}")
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    for f in ["build.py", "vnni_decode.c", "vnni_decode.h",
              "vnni_prefill.c", "vnni_prefill.h"]:
        shutil.copy(ROOT / "engine-v20-residue" / f, src / f)
    (src / "engine.rt").write_text(rt_text)
    out.mkdir(parents=True, exist_ok=True)
    # reuse library objects from shipped build if present
    ship_obj = pathlib.Path("/tmp/s709-ship/obj")
    if ship_obj.exists() and not (out / "obj").exists():
        shutil.copytree(ship_obj, out / "obj")
    env = dict(os.environ, OUT=str(out))
    subprocess.run([sys.executable, "build.py"], cwd=src, env=env,
                   check=True, capture_output=True, text=True)
    return out / "engine_residue"


def run_logits(binary, name):
    log = pathlib.Path(f"/tmp/s709-kl/{name}.log")
    with open(log, "w") as f:
        subprocess.run(["taskset", "-c", "3", str(binary), MODEL,
                        "--score", "--vnni", "auto",
                        ",".join(map(str, IDS[:49])), "1"],
                       stdout=f, stderr=subprocess.STDOUT,
                       timeout=1800, check=True)
    logits, vocab = {}, None
    for line in open(log):
        if line.startswith("klpos "):
            kv = dict(x.split("=") for x in line.split()[1:])
            vocab = int(kv["vocab"])
        elif line.startswith("L "):
            p = line.split()
            pos, base = int(p[1]), int(p[2])
            if pos in POS:
                logits.setdefault(pos, [0.0] * vocab)
                for i, v in enumerate(p[3:]):
                    logits[pos][base + i] = float(v)
    assert sorted(logits) == POS, (name, sorted(logits))
    return logits


def logprobs(x):
    m = max(x)
    lse = m + math.log(sum(math.exp(v - m) for v in x))
    return [v - lse for v in x]


def main():
    print("loadavg", os.getloadavg(), flush=True)
    shipped_rt = (ROOT / "engine-v20-residue/engine.rt").read_text()
    cand_rt_path = pathlib.Path("/tmp/s709-kl/candidate.rt")
    cand_rt_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "transform.py"),
                    str(ROOT / "engine-v20-residue/engine.rt"),
                    str(cand_rt_path)], check=True)
    bins = {}
    for name, rt in [("shipped", shipped_rt),
                     ("candidate", cand_rt_path.read_text())]:
        bins[name] = build(name, dump_rt(rt))
        print("built", name, bins[name], flush=True)
    lp = {name: {pos: logprobs(x) for pos, x in
                 run_logits(bins[name], name).items()}
          for name in bins}
    kls, maxdiff, top1 = [], 0.0, 0
    per_pos = []
    for pos in POS:
        p, q = lp["candidate"][pos], lp["shipped"][pos]
        kl = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
        kl_rev = sum(math.exp(b) * (b - a) for a, b in zip(p, q))
        d = max(abs(a - b) for a, b in zip(p, q))
        maxdiff = max(maxdiff, d)
        top1 += int(max(range(len(p)), key=p.__getitem__) ==
                    max(range(len(q)), key=q.__getitem__))
        kls.append(kl)
        per_pos.append((pos, kl, kl_rev, d))
    kls_sorted = sorted(kls, reverse=True)
    top4_share = (sum(kls_sorted[:4]) / sum(kls)) if sum(kls) > 0 else 0.0
    print(f"KL(candidate||shipped) mean={sum(kls)/len(kls):.3e} "
          f"max={max(kls):.3e} top4_share={top4_share:.4f}")
    print(f"max|logprob diff|={maxdiff:.3e} top1={top1}/{len(POS)}")
    for pos, kl, kl_rev, d in per_pos:
        print(f"pos={pos} kl={kl:.3e} kl_rev={kl_rev:.3e} maxdiff={d:.3e}")


if __name__ == "__main__":
    main()
