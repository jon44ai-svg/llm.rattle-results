#!/usr/bin/env python3
"""Build answers.json (gen512 set) and answers-1024.json (Q3/Q5 gen1024,
Q1/Q2/Q4 same runs) from the raw logs in this dir. Text is the exact
text_begin..text_end content; note the engine decoder emits nothing
for control/user-defined ids, so <think>/</think>/EOS never appear in
text -- think emission is recorded from gen ids instead.
"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent

BASE = {
    "capital-of-france": "q1_capital_emptythink",
    "potus": "q2_potus_date",
    "date-dd-mm-yyyy": "q4_date_date",
}
SETS = {
    "answers.json": {**BASE, "js-vs-ts": "q3_js_ts_think512",
                     "sqrt-of-i": "q5_sqrt_i_think512"},
    "answers-1024.json": {**BASE, "js-vs-ts": "q3_js_ts_think1024",
                          "sqrt-of-i": "q5_sqrt_i_think1024"},
}
ORDER = ["capital-of-france", "potus", "js-vs-ts",
         "date-dd-mm-yyyy", "sqrt-of-i"]


def parse(name):
    t = (HERE / f"{name}.txt").read_text()
    gen = [int(ln.split()[2]) for ln in t.splitlines()
           if ln.startswith("gen ")]
    text = re.search(r"text_begin\n(.*?)\ntext_end", t, re.S).group(1)
    kv = dict(p.split("=", 1) for ln in t.splitlines()
              if ln.startswith("timing ")
              for p in ln.split()[1:] if "=" in p)
    return {
        "text": text,
        "prefill_tok_s": float(kv["prefill_tok_s"]),
        "generation_tok_s": float(kv["decode_tok_s"]),
        "prompt_tokens": int(kv["prefill_tokens"]),
        "generated_tokens": len(gen),
        "log": f"{name}.txt",
        "think_start_emitted": 151667 in gen,
        "think_start_index": gen.index(151667) if 151667 in gen else None,
        "think_end_emitted": 151668 in gen,
        "think_end_index": gen.index(151668) if 151668 in gen else None,
        "eos_emitted": bool(gen) and gen[-1] == 151645,
    }


for out, mapping in SETS.items():
    data = {
        "model": "Qwen3-0.6B",
        "quant": "Q4_K_M",
        "hardware": "VM t1 (taskset -c 3, engine_thinkfix = engine-v12 + think-mask fix, defaults repack/simd, greedy)",
        "engine": "llm.rattle engine-v12+thinkfix (qa-thinkfix)",
        "answers": {qid: parse(mapping[qid]) for qid in ORDER},
    }
    (HERE / out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print("wrote", out)
