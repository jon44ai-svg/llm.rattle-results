#!/usr/bin/env python3
"""s169: what does one verify pass cost with the EXISTING prefill chunk?

Runs engine-v17 with --ids prefixes of engine-v17/ids_pp128.txt at
lengths 4..128, --chunk 32|64, --prefill repack|orig-drop, gen 2,
taskset -c 3 [VM t1], 2 reps, reports prefill_s (the chunk pass) and
decode_tok_s from the timing line. A speculative verify of k draft
tokens is a chunk of k+1 tokens at an existing KV position; this
measures the same chunk machinery at prompt start (attention span
differs, matmat dominates, so this is the right order).
"""
import json, os, re, statistics, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.expanduser("~/workspace/llm.rattle-build/engine_v17")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(os.path.dirname(HERE), "engine-v17", "ids_pp128.txt")).read().split()

rows = []
for mode in ("orig-drop", "repack"):
    for chunk in (32, 64):
        for n in (4, 8, 16, 32, 64, 128):
            if n > chunk and n != 128:
                continue
            samples = []
            for rep in range(2):
                cmd = ["taskset", "-c", "3", ENGINE, MODEL,
                       "--ids", ",".join(IDS[:n]), "--gen", "2",
                       "--prefill", mode, "--chunk", str(chunk)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                              r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                              r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", r.stdout)
                if not m:
                    raise SystemExit(f"no timing line {mode} chunk{chunk} n{n}:\n{r.stdout[-800:]}{r.stderr[-400:]}")
                samples.append({"prefill_s": float(m.group(2)),
                                "decode_tok_s": float(m.group(6))})
            row = {"mode": mode, "chunk": chunk, "n": n, "samples": samples,
                   "prefill_s_median": statistics.median(s["prefill_s"] for s in samples)}
            rows.append(row)
            print(f"{mode:10} chunk{chunk:<3} n={n:<4} prefill_s="
                  f"{[s['prefill_s'] for s in samples]} dec_tok_s="
                  f"{[s['decode_tok_s'] for s in samples]}", flush=True)

with open(os.path.join(HERE, "verify_cost.json"), "w") as f:
    json.dump(rows, f, indent=1)
