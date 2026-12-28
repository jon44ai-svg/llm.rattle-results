#!/usr/bin/env python3
"""s426: offline longest-match copy acceptance vs s425 c(N).

Simulates greedy speculative rounds (s169 semantics) on token streams
already in the repo: 7 exact-greedy gen streams + 3 teacher-forced
repo streams from perf-speculative/raw/, plus 6 expanded repo files
tokenized locally with the reference encoder over the local GGUF
vocab/merges (sha-verified, no download; --no-expanded skips that).

Drafts: fixed n=2,3 prompt-lookup (s169 replication) and
longest-match m=2,3,4,5 (longest context suffix occurring earlier
with a known continuation, tie = most recent). k=1..7 draft tokens,
verify width N=k+1 priced at s425 c_step_est [VM t1]:
speedup = tok/round / (coverage*c(k+1) + (1-coverage)).

Writes results.json + results.txt next to this file. Deterministic.
Usage: python3 study.py [--no-expanded]
"""
import hashlib, json, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RAW = os.path.join(REPO, "perf-speculative", "raw")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
MODEL_SHA = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"

# s425 perf-verify-curve c_step_est, N = k+1 verify positions [VM t1]
C_STEP = {2: 1.612, 3: 2.443, 4: 3.702, 5: 4.221, 6: 5.541, 7: 6.565, 8: 7.200}
KS = range(1, 8)
GEN = ["qa_sky", "code_fib", "list_primes", "copy_para",
       "json_people", "count_words", "essay_cache"]
REPO_S169 = ["repo_readme", "repo_engine_v17_readme", "repo_claude"]
EXPANDED = [  # (name, kind, path, char cap)
    ("exp_dead_ends", "prose", "docs/DEAD-ENDS.md", 12000),
    ("exp_spec_readme", "prose", "perf-speculative/README.md", 12000),
    ("exp_root_readme", "prose", "README.md", 12000),
    ("exp_code_py", "code", "perf-speculative/acceptance.py", 12000),
    ("exp_code_c", "code", "perf-verify-curve/verify_curve.c", 12000),
    ("exp_json", "json", "perf-speculative/acceptance.json", 12000),
]
VALIDATE = [  # s169 REPO_TEXTS: (raw name, path, char cap)
    ("repo_readme", "README.md", 6000),
    ("repo_engine_v17_readme", "engine-v17/README.md", 6000),
    ("repo_claude", "CLAUDE.md", 3000),
]


def parse_stream(path):
    prompt, gen = [], []
    for line in open(path):
        if line.startswith("prompt_ids "):
            prompt = [int(x) for x in line.split()[1].split(",")]
        elif re.match(r"gen \d+ \d+$", line.strip()):
            gen.append(int(line.split()[2]))
    return prompt, gen


def load_encoder():
    sys.path.insert(0, os.path.join(REPO, "loader", "gguf"))
    sys.path.insert(0, os.path.join(REPO, "tokenizer", "encode"))
    import gguf_ref
    from reference import ReferenceEncoder
    data = open(MODEL, "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    assert sha == MODEL_SHA, f"model sha mismatch: {sha}"
    g = gguf_ref.parse(data)
    merges = [tuple(m.split(" ")) for m in g.metadata["tokenizer.ggml.merges"]]
    return ReferenceEncoder(g.metadata["tokenizer.ggml.tokens"],
                            g.metadata["tokenizer.ggml.token_type"], merges)


def draft_tables(seq, ctx0_len):
    """Precompute, for every context length L in [ctx0_len, len(seq)],
    the draft source chosen by each algorithm from context seq[:L].
    Returns {algo: {L: (match_len, draft_tuple_up_to_7)}} where algo is
    'longest' or 'fixed2'/'fixed3'. Draft tokens are truncated to the
    known context, exactly as s169's ctx[i+n:i+n+k]."""
    tables = {"longest": {}, "fixed2": {}, "fixed3": {}}
    # index end positions by final bigram / start positions by n-gram
    bigram_ends = defaultdict(list)
    for pos in range(1, len(seq)):
        bigram_ends[(seq[pos - 1], seq[pos])].append(pos)
    ngram_starts = {n: defaultdict(list) for n in (2, 3)}
    for n in (2, 3):
        for i in range(len(seq) - n + 1):
            ngram_starts[n][tuple(seq[i:i + n])].append(i)

    for L in range(ctx0_len, len(seq) + 1):
        if L >= 2:
            best_len, best_pos = 0, None
            for pos in bigram_ends.get((seq[L - 2], seq[L - 1]), ()):
                if pos > L - 2:  # need continuation seq[pos+1] inside ctx
                    break
                m = 2
                while (L - m - 1 >= 0 and pos - m >= 0
                       and seq[L - m - 1] == seq[pos - m]):
                    m += 1
                if m > best_len or (m == best_len and pos > best_pos):
                    best_len, best_pos = m, pos
            if best_pos is not None:
                draft = tuple(seq[best_pos + 1:min(best_pos + 8, L)])
                if draft:
                    tables["longest"][L] = (best_len, draft)
        for n in (2, 3):
            if L < n + 1:
                continue
            key = tuple(seq[L - n:L])
            cand = None
            for i in ngram_starts[n].get(key, ()):
                if i > L - n - 1:
                    break
                cand = i  # most recent occurrence with continuation
            if cand is not None:
                draft = tuple(seq[cand + n:min(cand + n + 7, L)])
                if draft:
                    tables[f"fixed{n}"][L] = (n, draft)
    return tables


def simulate(seq, ctx0_len, table, min_match, k):
    """Greedy speculative rounds over target seq[ctx0_len:]."""
    L, rounds, draft_rounds, drafted, accepted, tokens = ctx0_len, 0, 0, 0, 0, 0
    match_sum, match_max = 0, 0
    while L < len(seq):
        rounds += 1
        hit = table.get(L)
        if hit is None or hit[0] < min_match or not hit[1][:k]:
            step = 1
        else:
            d = hit[1][:k]
            draft_rounds += 1
            drafted += len(d)
            match_sum += hit[0]
            match_max = max(match_max, hit[0])
            acc = 0
            while acc < len(d) and L + acc < len(seq) and d[acc] == seq[L + acc]:
                acc += 1
            accepted += acc
            step = min(acc + 1, len(seq) - L)
        tokens += step
        L += step
    return {"rounds": rounds, "draft_rounds": draft_rounds,
            "drafted": drafted, "accepted": accepted, "tokens": tokens,
            "match_sum": match_sum, "match_max": match_max}


def finish(agg, k):
    cov = agg["draft_rounds"] / agg["rounds"] if agg["rounds"] else 0.0
    tpr = agg["tokens"] / agg["rounds"] if agg["rounds"] else 0.0
    c = C_STEP[k + 1]
    return {**agg,
            "coverage": cov,
            "alpha": agg["accepted"] / agg["drafted"] if agg["drafted"] else 0.0,
            "tok_per_round": tpr,
            "c_step": c,
            "speedup": tpr / (cov * c + (1 - cov)) if agg["rounds"] else 0.0,
            "c_max_breakeven": (tpr - (1 - cov)) / cov if cov else None,
            "mean_match_len": (agg["match_sum"] / agg["draft_rounds"]
                               if agg["draft_rounds"] else 0.0)}


def main():
    streams = {}  # name -> (kind, seq, ctx0_len)
    for name in GEN:
        p, g = parse_stream(os.path.join(RAW, f"gen_{name}.txt"))
        if g and g[-1] in (151645, 151643):
            g = g[:-1]
        streams[name] = ("gen", p + g, len(p))
    for name in REPO_S169:
        p, _ = parse_stream(os.path.join(RAW, f"tok_{name}.txt"))
        streams[name] = ("repo_s169", p, 64)

    validation = {}
    if "--no-expanded" not in sys.argv:
        enc = load_encoder()
        for raw_name, path, cap in VALIDATE:
            text = open(os.path.join(REPO, path), encoding="utf-8").read()[:cap]
            ids = enc.encode(text)
            ref, _ = parse_stream(os.path.join(RAW, f"tok_{raw_name}.txt"))
            validation[raw_name] = {"exact": ids == ref,
                                    "enc_len": len(ids), "ref_len": len(ref)}
        for name, kind, path, cap in EXPANDED:
            text = open(os.path.join(REPO, path), encoding="utf-8").read()[:cap]
            ids = enc.encode(text)
            streams[name] = (f"repo_expanded_{kind}", ids, 64)

    algos = [("fixed2", "fixed2", 2), ("fixed3", "fixed3", 3)] + \
            [(f"longest_m{m}", "longest", m) for m in (2, 3, 4, 5)]
    per_stream = {}
    for name, (kind, seq, ctx0) in streams.items():
        tables = draft_tables(seq, ctx0)
        per_stream[name] = {"kind": kind, "ctx_len": ctx0,
                            "target_len": len(seq) - ctx0, "configs": {}}
        for label, table_name, min_match in algos:
            for k in KS:
                agg = simulate(seq, ctx0, tables[table_name], min_match, k)
                per_stream[name]["configs"][f"{label}_k{k}"] = finish(agg, k)

    groups = {
        "pooled_gen": GEN,
        "copy_json": ["copy_para", "json_people"],
        "noncopy_gen": [n for n in GEN if n not in ("copy_para", "json_people")],
        "pooled_repo_s169": REPO_S169,
    }
    exp = [n for n, (kind, _, _) in streams.items()
           if kind.startswith("repo_expanded")]
    if exp:
        groups["pooled_repo_expanded"] = exp
        groups["exp_prose"] = [n for n in exp
                               if streams[n][0] == "repo_expanded_prose"]
        groups["exp_code_json"] = [n for n in exp
                                   if streams[n][0] != "repo_expanded_prose"]
    pooled = {}
    for gname, names in groups.items():
        pooled[gname] = {"streams": names, "configs": {}}
        for label, _, _ in algos:
            for k in KS:
                key = f"{label}_k{k}"
                agg = {f: sum(per_stream[n]["configs"][key][f] for n in names)
                       for f in ("rounds", "draft_rounds", "drafted",
                                 "accepted", "tokens", "match_sum")}
                agg["match_max"] = max(per_stream[n]["configs"][key]["match_max"]
                                       for n in names)
                pooled[gname]["configs"][key] = finish(agg, k)

    out = {"c_step_s425": C_STEP, "tokenizer_validation": validation,
           "streams": per_stream, "groups": pooled}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(out, f, indent=1)

    lines = []
    def emit(s=""):
        lines.append(s)
        print(s)

    emit("s426 longest-match copy acceptance vs s425 c(N) [VM offline sim; c VM t1]")
    emit(f"tokenizer validation vs s169 tok_repo_*: {validation or 'skipped'}")
    for name, r in per_stream.items():
        emit(f"stream {name} ({r['kind']}) ctx={r['ctx_len']} target={r['target_len']}")

    def table(title, configs, keys):
        emit(f"\n{title}")
        emit(f"{'cfg':14} {'cover':>6} {'alpha':>6} {'tok/rnd':>8} "
             f"{'c(N)':>6} {'speedup':>8} {'c_max':>6} {'match':>6}")
        for key in keys:
            m = configs[key]
            cmax = f"{m['c_max_breakeven']:.2f}" if m["c_max_breakeven"] else "-"
            emit(f"{key:14} {m['coverage']:6.3f} {m['alpha']:6.3f} "
                 f"{m['tok_per_round']:8.3f} {m['c_step']:6.3f} "
                 f"{m['speedup']:8.3f} {cmax:>6} {m['mean_match_len']:6.1f}")

    focus = [f"{a}_k{k}" for a in ("fixed2", "fixed3", "longest_m2",
                                   "longest_m3", "longest_m4")
             for k in (1, 2, 4, 7)]
    for gname in groups:
        table(gname, pooled[gname]["configs"], focus)
    for name in GEN + REPO_S169 + exp:
        table(name, per_stream[name]["configs"],
              [f"{a}_k{k}" for a in ("fixed2", "longest_m2", "longest_m3")
               for k in (1, 4)])

    emit("\nbest speedup per group (all algos/k):")
    for gname in groups:
        cfgs = pooled[gname]["configs"]
        best = max(cfgs, key=lambda key: cfgs[key]["speedup"])
        m = cfgs[best]
        emit(f"{gname:24} {best:14} speedup={m['speedup']:.3f} "
             f"tok/rnd={m['tok_per_round']:.3f} cover={m['coverage']:.3f} "
             f"alpha={m['alpha']:.3f}")
    emit("\nbest longest-match speedup per stream:")
    for name in streams:
        cfgs = {key: v for key, v in per_stream[name]["configs"].items()
                if key.startswith("longest")}
        best = max(cfgs, key=lambda key: cfgs[key]["speedup"])
        m = cfgs[best]
        emit(f"{name:24} {best:14} speedup={m['speedup']:.3f} "
             f"tok/rnd={m['tok_per_round']:.3f} cover={m['coverage']:.3f} "
             f"alpha={m['alpha']:.3f}")

    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
