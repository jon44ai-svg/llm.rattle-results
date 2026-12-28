#!/usr/bin/env python3
"""s630 KL root isolation [VM t1]: ours flag variants x ggml
server variants, 8 positions, exact full-vocab KL."""
import ast, json, os, pathlib, subprocess, time, urllib.request
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
LL = os.path.expanduser("~/workspace/llm-test-vm/llama-b13368/llama-b13368")
BIN = os.environ.get("BIN", "/tmp/kl-root-630/engine_v20vnni")
POS = [16, 18, 20, 26, 30, 32, 40, 47]
IDS = ast.literal_eval((HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
print("loadavg", os.getloadavg(), flush=True)

def ours(name, args):
    out = HERE / f"ours_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--score"] + args +
                           [",".join(map(str, IDS[:49])), "1"],
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1200, check=True)
    logits, vocab = {}, None
    for line in open(out):
        if line.startswith("klpos "):
            kv = dict(x.split("=") for x in line.split()[1:])
            vocab = int(kv["vocab"])
        elif line.startswith("L "):
            p = line.split(); pos, base = int(p[1]), int(p[2])
            if pos in POS:
                logits.setdefault(pos, np.empty(vocab))
                v = np.array(p[3:], dtype=np.float64)
                logits[pos][base:base + len(v)] = v
    assert sorted(logits) == POS, (name, sorted(logits))
    lp = {}
    for pos in POS:
        x = logits[pos]; m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    print("ours", name, "done", flush=True)
    return lp

def ggml(name, extra, port):
    cache = HERE / f"ggml_{name}.npz"
    if cache.exists():
        z = np.load(cache); return {int(k): z[k] for k in z.files}
    srv = subprocess.Popen(["taskset", "-c", "3", f"{LL}/llama-server",
                            "-m", MODEL, "-c", "512", "-t", "1",
                            "--port", str(port), "--host", "127.0.0.1"] + extra,
                           stdout=open(HERE / f"server_{name}.log", "w"),
                           stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                if b'"status":"ok"' in urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=2).read():
                    break
            except Exception:
                time.sleep(1)
        lp = {}
        for pos in POS:
            body = json.dumps({"prompt": IDS[:pos + 1], "n_predict": 1,
                               "n_probs": 151936, "temperature": 0,
                               "cache_prompt": False}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                         body, {"Content-Type": "application/json"})
            resp = json.load(urllib.request.urlopen(req, timeout=600))
            tl = resp["completion_probabilities"][0]["top_logprobs"]
            assert len(tl) == 151936
            arr = np.empty(151936)
            for e in tl:
                arr[e["id"]] = e["logprob"]
            lp[pos] = arr
            print("ggml", name, pos, flush=True)
        np.savez_compressed(cache, **{str(k): v for k, v in lp.items()})
        return lp
    finally:
        srv.terminate()
        try: srv.wait(timeout=10)
        except Exception: srv.kill()

OURS = {
    "baseline": ["--kv", "f32", "--vnni", "off", "--attn", "simd"],
    "attn_exact": ["--kv", "f32", "--vnni", "off", "--attn", "exact"],
    "attn_w": ["--kv", "f32", "--vnni", "off", "--attn", "w"],
    "kv_f16": ["--kv", "f16", "--vnni", "off", "--attn", "simd"],
    "vnni_auto": ["--kv", "f32", "--vnni", "auto", "--attn", "simd"],
}
GGML = {
    "default": [],
    "f32kv": ["-ctk", "f32", "-ctv", "f32"],
    "faoff": ["--flash-attn", "off"],
    "f32kv_faoff": ["-ctk", "f32", "-ctv", "f32", "--flash-attn", "off"],
    # ub1 exploratory arm dropped: llama-server b13368 asserts
    # n_outputs_max with -b 1 -ub 1 (server_ub1.log).
}
ours_lp = {n: ours(n, a) for n, a in OURS.items()}
ggml_lp = {n: ggml(n, a, 18100 + i) for i, (n, a) in enumerate(GGML.items())}

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

res = {"pos": POS, "loadavg_end": os.getloadavg(), "pairs": {}}
for gn, g in ggml_lp.items():
    for on, o in ours_lp.items():
        per = {pos: kl(g[pos], o[pos]) for pos in POS}
        vals = sorted(per.values(), reverse=True)
        gaps = {}
        for pos in POS:
            top = int(np.argmax(g[pos]))
            gaps[pos] = float(g[pos][top] - o[pos][top])
        res["pairs"][f"ggml_{gn}__ours_{on}"] = {
            "kl_mean": float(np.mean(list(per.values()))),
            "kl_per_pos": {str(k): v for k, v in per.items()},
            "top4_share": float(sum(vals[:4]) / sum(vals)),
            "flips": int(sum(np.argmax(g[p]) != np.argmax(o[p]) for p in POS)),
            "ggml_top_lp_gap": {str(k): v for k, v in gaps.items()},
        }
        r = res["pairs"][f"ggml_{gn}__ours_{on}"]
        print(f"{gn:14s} vs {on:12s} KLmean={r['kl_mean']:.4f} "
              f"top4={r['top4_share']:.3f} flips={r['flips']} "
              f"gap30={gaps[30]:.3f} gap18={gaps[18]:.3f} gap26={gaps[26]:.3f}",
              flush=True)
# ours-vs-ours identity checks
for on in OURS:
    d = max(float(np.abs(ours_lp[on][p] - ours_lp["baseline"][p]).max())
            for p in POS)
    res.setdefault("ours_max_lp_diff_vs_baseline", {})[on] = d
    print("ours diff vs baseline", on, d, flush=True)
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
