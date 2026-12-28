#!/usr/bin/env python3
"""s430 KL + top-20 harness vs ggml [VM t1].

Assumes llama-server (b13368) already running on $KL_PORT
(run.sh starts/stops it) and ./engine_kl built (run.sh).
Steps: tokenization gate (engine --raw alice.txt prompt_ids
vs ggml llama-tokenize ids), engine --score full-logits dump
(pos 16..47, ids[:49] teacher-forced), ggml full-vocab
logprobs per position via /completion n_probs=vocab with
exact token-id prefix prompts, exact KL both directions,
top-20 overlap, tail masses. Writes results.json +
raw_top1000.txt; full dumps stay local (gitignored, hashed).
"""
import ast
import hashlib
import json
import os
import pathlib
import subprocess
import time
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
PORT = os.environ.get("KL_PORT", "18099")
POS = list(range(16, 48))  # 32 positions


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t_start = time.time()
    loadavg_start = os.getloadavg()
    print("loadavg_start", loadavg_start, flush=True)
    ggml_ids = ast.literal_eval((HERE / "ggml_ids.txt").read_text())
    alice = (HERE.parent / "bench-perplexity/corpus/alice.txt").read_text()

    # --- tokenization gate: engine encodes alice.txt raw ---
    r = subprocess.run(
        ["taskset", "-c", "3", str(HERE / "engine_kl"), MODEL,
         "--raw", "--prompt", alice, "--gen", "1", "--kv", "f32"],
        capture_output=True, text=True, timeout=600)
    (HERE / "engine_tok.log").write_text(r.stdout)
    (HERE / "engine_tok.err").write_text(r.stderr)
    eng_ids = None
    for line in r.stdout.splitlines():
        if line.startswith("prompt_ids "):
            eng_ids = [int(x) for x in line.split()[1].split(",")]
    assert eng_ids is not None, "no prompt_ids in engine_tok.log"
    tok_gate = eng_ids == ggml_ids
    print(f"tokenization gate: engine {len(eng_ids)} ids, "
          f"ggml {len(ggml_ids)} ids, equal={tok_gate}", flush=True)
    if not tok_gate:
        for i, (a, b) in enumerate(zip(eng_ids, ggml_ids)):
            if a != b:
                print("first mismatch at", i, a, b)
                break
        raise SystemExit("TOKENIZATION GATE FAILED")

    # --- ours: teacher-forced full logits, pos 16..47 ---
    ids49 = ggml_ids[:49]
    t0 = time.time()
    with open(HERE / "engine_full.log", "w") as out, \
            open(HERE / "engine_full.err", "w") as err:
        subprocess.run(
            ["taskset", "-c", "3", str(HERE / "engine_kl"), MODEL,
             "--score", "--kv", "f32",
             ",".join(map(str, ids49)), "1"],
            stdout=out, stderr=err, timeout=900, check=True)
    eng_secs = time.time() - t0
    print(f"engine score dump {eng_secs:.1f}s", flush=True)

    ours_logits = {}
    ours_lse = {}
    score_lines = []
    vocab = None
    with open(HERE / "engine_full.log") as f:
        for line in f:
            if line.startswith("L "):
                p = line.split()
                pos, base = int(p[1]), int(p[2])
                vals = np.array(p[3:], dtype=np.float64)
                if pos not in ours_logits:
                    ours_logits[pos] = np.empty(vocab)
                ours_logits[pos][base:base + len(vals)] = vals
            elif line.startswith("klpos "):
                kv = dict(x.split("=") for x in line.split()[1:])
                vocab = int(kv["vocab"])
                ours_lse[int(kv["pos"])] = float(kv["lse"])
            elif line.startswith("score ") or line.startswith("ppl "):
                score_lines.append(line.rstrip())
    assert sorted(ours_logits) == POS, sorted(ours_logits)
    (HERE / "engine_score_lines.txt").write_text(
        "\n".join(score_lines) + "\n")

    # --- ggml: full-vocab logprobs per exact id prefix ---
    ggml_lp = {}
    ggml_secs = []
    for pos in POS:
        t0 = time.time()
        body = json.dumps({
            "prompt": ggml_ids[:pos + 1], "n_predict": 1,
            "n_probs": vocab, "temperature": 0,
            "cache_prompt": False}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/completion", body,
            {"Content-Type": "application/json"})
        resp = json.load(urllib.request.urlopen(req, timeout=300))
        tl = resp["completion_probabilities"][0]["top_logprobs"]
        assert len(tl) == vocab, (pos, len(tl))
        arr = np.empty(vocab)
        for e in tl:
            arr[e["id"]] = e["logprob"]
        ggml_lp[pos] = arr
        ggml_secs.append(time.time() - t0)
        print(f"ggml pos {pos} {ggml_secs[-1]:.1f}s", flush=True)

    # --- metrics ---
    rows = []
    raw_top = []
    for pos in POS:
        lo = ours_logits[pos]
        lse = np.logaddexp.reduce(lo)
        lp_o = lo - lse
        lp_g = ggml_lp[pos]
        # ggml logprobs may not sum to exactly 1 in f32; renormalise
        lse_g = np.logaddexp.reduce(lp_g)
        lp_gn = lp_g - lse_g
        p_g, p_o = np.exp(lp_gn), np.exp(lp_o)
        kl_go = float(np.sum(p_g * (lp_gn - lp_o)))
        kl_og = float(np.sum(p_o * (lp_o - lp_gn)))
        top_g = np.argsort(-lp_gn)[:10000]
        top_o = np.argsort(-lp_o)[:10000]
        ov20 = len(set(top_g[:20].tolist()) & set(top_o[:20].tolist()))
        target = ggml_ids[pos + 1]
        rows.append({
            "pos": pos, "target": target,
            "kl_ggml_ours": kl_go, "kl_ours_ggml": kl_og,
            "top1_ggml": int(top_g[0]), "top1_ours": int(top_o[0]),
            "top1_agree": bool(top_g[0] == top_o[0]),
            "top20_overlap": ov20,
            "tail1000_ggml": float(1 - p_g[top_g[:1000]].sum()),
            "tail1000_ours": float(1 - p_o[top_o[:1000]].sum()),
            "tail10000_ggml": float(1 - p_g[top_g].sum()),
            "tail10000_ours": float(1 - p_o[top_o].sum()),
            "entropy_ggml": float(-np.sum(p_g * lp_gn)),
            "entropy_ours": float(-np.sum(p_o * lp_o)),
            "nll_ggml": float(-lp_gn[target]),
            "nll_ours": float(-lp_o[target]),
            "lse_ours_printed": ours_lse[pos],
            "lse_ours_recomputed": float(lse),
            "ggml_logprob_lse": float(lse_g),
            "max_abs_dlogprob_top20union": float(np.max(np.abs(
                lp_gn[list(set(top_g[:20].tolist()) |
                             set(top_o[:20].tolist()))] -
                lp_o[list(set(top_g[:20].tolist()) |
                            set(top_o[:20].tolist()))]))),
        })
        raw_top.append(f"pos {pos} target {target}")
        raw_top.append("ggml_top1000 " + " ".join(
            f"{i}:{lp_gn[i]:.6f}" for i in top_g[:1000]))
        raw_top.append("ours_top1000 " + " ".join(
            f"{i}:{lp_o[i]:.6f}" for i in top_o[:1000]))
        print(f"pos {pos} KL(g||o)={kl_go:.6f} KL(o||g)={kl_og:.6f} "
              f"ov20={ov20} top1_agree={rows[-1]['top1_agree']}",
              flush=True)
    (HERE / "raw_top1000.txt").write_text("\n".join(raw_top) + "\n")

    def agg(key):
        v = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(v.mean()), "median": float(np.median(v)),
                "min": float(v.min()), "max": float(v.max())}

    summary = {
        "label": "[VM t1] taskset -c 3, ggml -t 1",
        "model_sha256": sha256(MODEL),
        "alice_sha256": sha256(
            HERE.parent / "bench-perplexity/corpus/alice.txt"),
        "engine_full_log_sha256": sha256(HERE / "engine_full.log"),
        "engine_full_log_bytes": (HERE / "engine_full.log").stat().st_size,
        "tokenization_gate_equal": tok_gate,
        "n_positions": len(rows), "positions": [POS[0], POS[-1]],
        "vocab": vocab,
        "loadavg_start": list(loadavg_start),
        "loadavg_end": list(os.getloadavg()),
        "engine_score_secs": eng_secs,
        "ggml_secs_per_pos_mean": float(np.mean(ggml_secs)),
        "total_secs": time.time() - t_start,
        "kl_ggml_ours": agg("kl_ggml_ours"),
        "kl_ours_ggml": agg("kl_ours_ggml"),
        "top20_overlap": agg("top20_overlap"),
        "top1_agree": f"{sum(r['top1_agree'] for r in rows)}/{len(rows)}",
        "tail1000_ggml": agg("tail1000_ggml"),
        "tail1000_ours": agg("tail1000_ours"),
        "tail10000_ggml": agg("tail10000_ggml"),
        "nll_ggml": agg("nll_ggml"), "nll_ours": agg("nll_ours"),
        "rows": rows,
    }
    (HERE / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"},
                     indent=1))


if __name__ == "__main__":
    main()
