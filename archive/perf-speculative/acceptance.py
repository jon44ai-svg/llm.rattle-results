#!/usr/bin/env python3
"""s169: prompt-lookup (n-gram self-speculation) acceptance simulation.

Exact for greedy decoding: the verify pass accepts a draft token iff it
equals the target model's argmax, and the engine generations cached in
raw/ ARE the greedy argmax stream. So simulating draft+accept against
(prompt_ids, gen_ids) from a real engine run gives the exact acceptance
a prompt-lookup speculator would have seen, with no second model.

Repo-text streams are tokenized by the engine itself (--raw prompt,
gen 1; prompt_ids line) and simulated teacher-forced: draft from earlier
context vs the actual next tokens of the text (copy-heavy proxy).

Usage: python3 acceptance.py [--run]   # --run regenerates raw/ via engine
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
ENGINE = os.path.expanduser("~/workspace/llm.rattle-build/engine_v17")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
REPO = os.path.dirname(HERE)

PARA = ("The roofline model bounds performance by both compute and memory "
        "bandwidth. A kernel that streams its weights once per token is "
        "bandwidth bound, while a batched kernel reuses each weight across "
        "many tokens and becomes compute bound. Speculative decoding "
        "exploits this gap by verifying several draft tokens in one "
        "batched pass over the weights.")
PROMPTS = {
    "qa_sky": "Explain why the sky is blue, in detail, for a physics student.",
    "code_fib": "Write a Python function to compute Fibonacci numbers with memoization, then explain how it works line by line.",
    "list_primes": "List the first 20 prime numbers, one per line, each followed by its square.",
    "copy_para": f"Repeat the following paragraph exactly, then summarize it in one sentence:\n\n{PARA}",
    "json_people": "Write a JSON array of 10 objects, each with fields name, age and city, for fictional people.",
    "count_words": "Count from 1 to 40, writing each number in English words followed by the digit in parentheses, one per line.",
    "essay_cache": "Write a short essay about why cache locality matters for inference engines, with an introduction, three body paragraphs and a conclusion.",
}
REPO_TEXTS = {  # name -> (path, char cap)
    "repo_readme": ("README.md", 6000),
    "repo_engine_v17_readme": ("engine-v17/README.md", 6000),
    "repo_claude": ("CLAUDE.md", 3000),
}


def run_engine(args, out_name):
    cmd = ["taskset", "-c", "3", ENGINE, MODEL] + args
    print("+", " ".join(cmd[:6]), "...", out_name, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(RAW, out_name), "w") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"engine failed {out_name}: {r.stderr[-500:]}")


def regenerate():
    os.makedirs(RAW, exist_ok=True)
    for name, prompt in PROMPTS.items():
        run_engine(["--prompt", prompt, "--gen", "160"], f"gen_{name}.txt")
    for name, (path, cap) in REPO_TEXTS.items():
        text = open(os.path.join(REPO, path)).read()[:cap]
        run_engine(["--raw", "--prompt", text, "--gen", "1"], f"tok_{name}.txt")


def parse_stream(path):
    prompt, gen = [], []
    for line in open(path):
        if line.startswith("prompt_ids "):
            prompt = [int(x) for x in line.split()[1].split(",")]
        elif re.match(r"gen \d+ \d+$", line.strip()):
            gen.append(int(line.split()[2]))
    return prompt, gen


def draft(ctx, n, k):
    """Prompt-lookup: most recent earlier occurrence of ctx[-n:], take
    the k tokens that followed it. Returns [] if none / no continuation."""
    if len(ctx) < n + 1:
        return []
    key = ctx[-n:]
    for i in range(len(ctx) - n - 1, -1, -1):
        if ctx[i:i + n] == key:
            return ctx[i + n:i + n + k]
    return []


def simulate(ctx0, target, n, k):
    """Greedy speculative rounds over target stream. A round drafts up to
    k, accepts the longest matching prefix, and always yields +1 bonus/
    correction token from the verify pass (except at stream end).
    No-draft rounds fall back to a plain decode step (1 token)."""
    ctx = list(ctx0)
    i, rounds, draft_rounds, drafted, accepted, tokens = 0, 0, 0, 0, 0, 0
    while i < len(target):
        d = draft(ctx, n, k)
        rounds += 1
        if not d:
            step = 1
        else:
            draft_rounds += 1
            drafted += len(d)
            acc = 0
            while acc < len(d) and i + acc < len(target) and d[acc] == target[i + acc]:
                acc += 1
            accepted += acc
            step = min(acc + 1, len(target) - i)
        ctx.extend(target[i:i + step])
        tokens += step
        i += step
    return {
        "rounds": rounds, "draft_rounds": draft_rounds,
        "coverage": draft_rounds / rounds if rounds else 0.0,
        "drafted": drafted, "accepted": accepted,
        "alpha_per_drafted": accepted / drafted if drafted else 0.0,
        "tokens_per_round": tokens / rounds if rounds else 0.0,
        "tokens": tokens,
    }


def main():
    if "--run" in sys.argv:
        regenerate()
    streams = {}
    for name in PROMPTS:
        p, g = parse_stream(os.path.join(RAW, f"gen_{name}.txt"))
        # drop trailing EOS stop token: generation ends there either way
        if g and g[-1] in (151645, 151643):
            g = g[:-1]
        streams[name] = ("gen", p, g)
    for name in REPO_TEXTS:
        p, _ = parse_stream(os.path.join(RAW, f"tok_{name}.txt"))
        # teacher-forced: first 64 tokens are context, rest is target
        streams[name] = ("repo", p[:64], p[64:])

    results = {}
    for name, (kind, ctx, target) in streams.items():
        results[name] = {"kind": kind, "ctx_len": len(ctx),
                         "target_len": len(target), "by_nk": {}}
        for n in (2, 3, 4, 5):
            for k in (2, 4, 6, 8):
                results[name]["by_nk"][f"n{n}k{k}"] = simulate(ctx, target, n, k)
    # pooled by kind
    for kind in ("gen", "repo"):
        names = [s for s in streams if streams[s][0] == kind]
        results[f"POOLED_{kind}"] = {"kind": kind, "by_nk": {}}
        for nk in results[names[0]]["by_nk"]:
            agg = {f: sum(results[s]["by_nk"][nk][f] for s in names)
                   for f in ("rounds", "draft_rounds", "drafted", "accepted", "tokens")}
            agg["coverage"] = agg["draft_rounds"] / agg["rounds"]
            agg["alpha_per_drafted"] = agg["accepted"] / agg["drafted"] if agg["drafted"] else 0.0
            agg["tokens_per_round"] = agg["tokens"] / agg["rounds"]
            results[f"POOLED_{kind}"]["by_nk"][nk] = agg

    with open(os.path.join(HERE, "acceptance.json"), "w") as f:
        json.dump(results, f, indent=1)

    for name, r in results.items():
        print(f"\n{name} ({r['kind']}) ctx={r.get('ctx_len','-')} target={r.get('target_len','-')}")
        print(f"{'cfg':8} {'cover':>6} {'alpha':>6} {'tok/round':>9}")
        for nk, m in r["by_nk"].items():
            print(f"{nk:8} {m['coverage']:6.3f} {m['alpha_per_drafted']:6.3f} "
                  f"{m['tokens_per_round']:9.3f}")


if __name__ == "__main__":
    main()
