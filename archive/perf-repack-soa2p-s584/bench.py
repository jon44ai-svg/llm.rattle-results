#!/usr/bin/env python3
"""s584 paired bench [VM t1]: cand vs decode2 base vs A/A.

pp128/gen128 --kv auto, taskset -c 3, interleaved rounds
with rotating arm order. Per-round paired ratios vs base
same round; median is the claim. gen_sha checked every run
against shipped pin 6f9867799d6f; plus one cand --kv f16
gate vs 4a9dee8c4031 before rounds.
"""
import hashlib, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(ROOT, "engine-v17", "ids_pp128.txt")).read().split())
ARMS = {"base": "/tmp/s584/engine_base", "cand": "/tmp/s584/engine_cand",
        "aa": "/tmp/s584/engine_base"}
ROUNDS = int(os.environ.get("ROUNDS", "5"))

def run(binpath, kv="auto"):
    r = subprocess.run(["taskset", "-c", "3", binpath, MODEL,
                        "--ids", IDS, "--gen", "128", "--chunk", "128",
                        "--kv", kv], capture_output=True, text=True, timeout=900)
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    m = re.search(r"prefill_tok_s=([\d.]+) decode_steps=\d+ decode_s=[\d.]+ decode_tok_s=([\d.]+)", r.stdout)
    assert r.returncode == 0 and m, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    return sha, float(m.group(1)), float(m.group(2))

def main():
    print(f"loadavg_start={os.getloadavg()} [VM t1] rounds={ROUNDS}", flush=True)
    sha, pp, tg = run(ARMS["cand"], kv="f16")
    print(f"[gate cand f16] gen_sha={sha} want=4a9dee8c4031 pp={pp} tg={tg} "
          f"{'PASS' if sha == '4a9dee8c4031' else 'FAIL'}", flush=True)
    if sha != "4a9dee8c4031":
        return 1
    ratios = {a: {"pp": [], "tg": []} for a in ("cand", "aa")}
    for rnd in range(ROUNDS):
        order = list(ARMS)[rnd % 3:] + list(ARMS)[:rnd % 3]
        res = {}
        for arm in order:
            t0 = time.time()
            sha, pp, tg = run(ARMS[arm])
            ok = sha == "6f9867799d6f"
            print(f"[r{rnd} {arm}] sha={sha} {'PASS' if ok else 'FAIL'} "
                  f"pp={pp:.2f} tg={tg:.2f} wall={time.time()-t0:.1f}s "
                  f"load={os.getloadavg()[0]:.1f}", flush=True)
            if not ok:
                return 1
            res[arm] = (pp, tg)
        for arm in ("cand", "aa"):
            ratios[arm]["pp"].append(res[arm][0] / res["base"][0])
            ratios[arm]["tg"].append(res[arm][1] / res["base"][1])
            print(f"[r{rnd} {arm}/base] pp={ratios[arm]['pp'][-1]:.4f} "
                  f"tg={ratios[arm]['tg'][-1]:.4f}", flush=True)
    for arm in ("cand", "aa"):
        for k in ("pp", "tg"):
            v = ratios[arm][k]
            print(f"RESULT {arm}/base {k} paired median={statistics.median(v):.4f} "
                  f"min={min(v):.4f} max={max(v):.4f} n={len(v)} [VM t1]", flush=True)
    print(f"loadavg_end={os.getloadavg()}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
