#!/usr/bin/env python3
"""s500 gates [VM t1]: q8tail identity/quality/bytes.

Paris tail-exactness vs f16, shipped f32/f16 pins pp128/gen128,
q8tail gen agreement vs f16, Gettysburg --score ppl vs f16,
banner bytes exact, bad --kv rejection, last-flag-wins, tiny
probe scalar path crossing age-out pos96. Speed is bench.py.
Identity/quality gates are contention-proof.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("BIN", "/tmp/s500/engine_v19kvq8")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


def run(path, args, timeout=1200):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", BIN, path] + args,
                       capture_output=True, text=True, timeout=timeout)
    print(f"[run {' '.join(args[-4:])}] rc={r.returncode} "
          f"wall_s={time.time() - t0:.1f} loadavg={os.getloadavg()}",
          flush=True)
    return r


def banner(r):
    lines = [ln for ln in r.stdout.splitlines()
             if ln.startswith("v19-kvq8perdim ")]
    return lines[0] if lines else ""


def gen_ids(r):
    return [ln.split()[2] for ln in r.stdout.splitlines()
            if ln.startswith("gen ")]


def sha(ids):
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]


def kv_bytes(r):
    m = re.search(r"kv_bytes_token=(\d+)", banner(r))
    return int(m.group(1)) if m else -1


def tiny(tmp):
    path = os.path.join(tmp, "tiny.gguf")
    with open(path, "wb") as f:
        f.write(mp.build(config=dict(context=8192)))
    # Scalar path (tiny d != 128), crossing first age-out pos96.
    r = run(path, ["--ids", "97", "--gen", "150", "--kv", "q8tail"])
    gate("tiny q8tail rc", r.returncode == 0)
    gate("tiny q8tail banner", "kv=q8tail " in banner(r), banner(r))
    gate("tiny q8tail gen count", len(gen_ids(r)) == 150,
         f"n={len(gen_ids(r))} sha={sha(gen_ids(r))}")
    # Last --kv flag wins, both orders.
    r = run(path, ["--ids", "97", "--gen", "1",
                   "--kv", "q8tail", "--kv", "f16"])
    gate("override q8tail then f16", "kv=f16 " in banner(r), banner(r))
    r = run(path, ["--ids", "97", "--gen", "1",
                   "--kv", "f16", "--kv", "q8tail"])
    gate("override f16 then q8tail", "kv=q8tail " in banner(r),
         banner(r))
    # Bad values reject naming all four modes.
    for bad in ("q8", "q8tail2"):
        r = run(path, ["--ids", "97", "--gen", "1", "--kv", bad])
        gate(f"bad --kv {bad} rejects",
             r.returncode != 0
             and "(f32|f16|auto|q8tail)" in (r.stdout + r.stderr),
             f"rc={r.returncode}")


def real():
    # Paris: cap60 <= 96, never quantizes; ids == f16 exactly.
    paris = {}
    for kv in ("q8tail", "f16"):
        r = run(MODEL, ["--gen", "20", "--kv", kv])
        paris[kv] = gen_ids(r)
        text = r.stdout.split("text_begin\n")[1].split("\ntext_end")[0] \
            if "text_begin\n" in r.stdout else ""
        print(f"[paris kv={kv}] sha={sha(paris[kv])} text={text!r}",
              flush=True)
        gate(f"paris {kv} rc+Paris",
             r.returncode == 0 and "Paris" in text)
    gate("paris q8tail ids == f16 ids (tail exact)",
         paris["q8tail"] == paris["f16"],
         f"q8={sha(paris['q8tail'])} f16={sha(paris['f16'])}")

    # pp128/gen128 pins + q8tail agreement + banner bytes cap256.
    pp = ["--ids", IDS, "--gen", "128", "--chunk", "128"]
    got = {}
    banners = {}
    for kv, want in (("f32", "6f9867799d6f"),
                     ("f16", "4a9dee8c4031"), ("q8tail", None)):
        r = run(MODEL, pp + ["--kv", kv])
        got[kv] = gen_ids(r)
        banners[kv] = r
        print(f"[pp128gen128 kv={kv}] sha={sha(got[kv])} "
              f"banner={banner(r)}", flush=True)
        gate(f"pp128 {kv} rc", r.returncode == 0)
        if want:
            gate(f"pp128 {kv} shipped pin", sha(got[kv]) == want,
                 sha(got[kv]))
    agree = sum(1 for a, b in zip(got["q8tail"], got["f16"]) if a == b)
    first_diff = next((i for i, (a, b) in
                       enumerate(zip(got["q8tail"], got["f16"]))
                       if a != b), None)
    print(f"[pp128 agreement] q8tail vs f16 {agree}/128 "
          f"first_diff_idx={first_diff}", flush=True)
    gate("pp128 q8tail agreement >=90% vs f16", agree >= 116,
         f"{agree}/128")

    # Banner bytes at cap256 exact: allocated/cap ceil.
    # qcap=192: 2*28*8*192*128 + 28*8*6*128*2 + 28*8*192*2
    #   + 2*28*8*96*128*2 = 22450176; /256 = 87696.
    gate("banner kv_bytes_token cap256 == 87696",
         kv_bytes(banners["q8tail"]) == 87696,
         f"got={kv_bytes(banners['q8tail'])}")

    # Gettysburg score ppl q8tail vs f16 (s422 owed gate).
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    ppl = {}
    for kv in ("f16", "q8tail"):
        r = run(MODEL, ["--raw", "--prompt", text, "--score",
                        "--kv", kv])
        lines = [ln for ln in r.stdout.splitlines()
                 if ln.startswith("ppl ")]
        print(f"[score kv={kv}] {lines}", flush=True)
        gate(f"score {kv} rc+ppl line", r.returncode == 0 and lines)
        if lines:
            ppl[kv] = (float(re.search(r"mean_nll=([\d.]+)",
                                       lines[0]).group(1)),
                       float(re.search(r"ppl=([\d.]+)",
                                       lines[0]).group(1)))
    if len(ppl) == 2:
        dnll = ppl["q8tail"][0] - ppl["f16"][0]
        print(f"[score delta] dnll={dnll:+.6f} "
              f"f16_ppl={ppl['f16'][1]} q8_ppl={ppl['q8tail'][1]}",
              flush=True)
        gate("score |dnll| <= 0.01 vs f16", abs(dnll) <= 0.01,
             f"dnll={dnll:+.6f}")


def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN} (run build.sh)", file=sys.stderr)
        return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tiny(tmp)
    real()
    print(f"{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
