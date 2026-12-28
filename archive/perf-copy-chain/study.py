#!/usr/bin/env python3
"""s427: gated copy-continuation chain variants vs s425 c(N).

Offline sim [VM], no engine change. Streams: 7 exact-greedy gen +
3 teacher-forced repo-s169 from perf-speculative/raw/ (as s426).
Variants: fixed-k longest-match (replication), adaptive-k
(threshold/ramp on match length), chain re-lookup (re-run
longest-match after each drafted token), agreement gate (all
occurrences of matched suffix agree on next token), combinations,
and oracle ceilings. Per-round pricing at s425 c_step_est [VM t1]:
cost = c(k_i+1) draft rounds, 1 no-draft; speedup = tokens/cost.
Draft cost priced 0 (favourable to GO). Deterministic.
Writes results.json + results.txt next to this file.
"""
import json, os, re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RAW = os.path.join(REPO, "perf-speculative", "raw")
# s425 perf-verify-curve c_step_est, N = k+1 verify positions [VM t1]
C_STEP = {2: 1.612, 3: 2.443, 4: 3.702, 5: 4.221, 6: 5.541, 7: 6.565, 8: 7.200}
GEN = ["qa_sky", "code_fib", "list_primes", "copy_para",
       "json_people", "count_words", "essay_cache"]
REPO_S169 = ["repo_readme", "repo_engine_v17_readme", "repo_claude"]
GROUPS = {"pooled_gen": GEN,
          "copy_json": ["copy_para", "json_people"],
          "noncopy_gen": [n for n in GEN if n not in ("copy_para", "json_people")],
          "pooled_repo_s169": REPO_S169}


def parse_stream(path):
    prompt, gen = [], []
    for line in open(path):
        if line.startswith("prompt_ids "):
            prompt = [int(x) for x in line.split()[1].split(",")]
        elif re.match(r"gen \d+ \d+$", line.strip()):
            gen.append(int(line.split()[2]))
    return prompt, gen


def longest_match(seq, L, ext=()):
    """Longest suffix of seq[:L]+ext occurring in context seq[:L]
    ending at p with continuation seq[p+1] inside context (p+1<L).
    Tie: most recent p. Returns (match_len, p) or (0, None)."""
    q = seq[:L] + list(ext)
    best_len, best_p = 0, None
    for p in range(L - 1):  # p+1 <= L-1 < L: continuation known
        if seq[p] != q[-1]:
            continue
        m = 1
        while (p - m >= 0 and len(q) - m - 1 >= 0
               and seq[p - m] == q[len(q) - m - 1]):
            m += 1
        if m > best_len or (m == best_len and p > best_p):
            best_len, best_p = m, p
    return best_len, best_p


def naive_longest(seq, L, ext=()):
    """Independent brute force for audit: try every length/pos."""
    q = seq[:L] + list(ext)
    for m in range(min(len(q), L), 0, -1):
        suf = q[len(q) - m:]
        cand = [p for p in range(m - 1, L - 1)
                if seq[p - m + 1:p + 1] == suf]
        if cand:
            return m, max(cand)
    return 0, None


class Stream:
    def __init__(self, seq, ctx0):
        self.seq, self.ctx0 = seq, ctx0
        self.info = {}       # L -> (match_len, draft7, agree)
        self.chain = {}      # (L, m) -> draft up to 7
        for L in range(ctx0, len(seq)):
            mlen, p = longest_match(seq, L)
            if p is None:
                self.info[L] = (0, (), False)
                continue
            draft = tuple(seq[p + 1:min(p + 8, L)])
            suf = seq[L - mlen:L]
            nxt = {seq[pp + 1] for pp in range(mlen - 1, L - 1)
                   if seq[pp - mlen + 1:pp + 1] == suf}
            self.info[L] = (mlen, draft, len(nxt) == 1)

    def chain_draft(self, L, m):
        key = (L, m)
        if key not in self.chain:
            ext = []
            while len(ext) < 7:
                mlen, p = longest_match(self.seq, L, tuple(ext))
                if p is None or mlen < m:
                    break
                ext.append(self.seq[p + 1])
            self.chain[key] = tuple(ext)
        return self.chain[key]


def simulate(st, policy):
    """policy(st, L) -> draft tuple (maybe empty). Oracle policies
    may read st.seq[L:] (ceiling only, labelled)."""
    seq, L = st.seq, st.ctx0
    agg = dict(rounds=0, draft_rounds=0, drafted=0, accepted=0,
               tokens=0, cost=0.0, draft_cost=0.0, match_sum=0)
    while L < len(seq):
        agg["rounds"] += 1
        d = policy(st, L)
        if not d:
            agg["cost"] += 1.0
            step = 1
        else:
            agg["draft_rounds"] += 1
            agg["drafted"] += len(d)
            agg["match_sum"] += st.info[L][0]
            c = C_STEP[len(d) + 1]
            agg["cost"] += c
            agg["draft_cost"] += c
            acc = 0
            while acc < len(d) and L + acc < len(seq) and d[acc] == seq[L + acc]:
                acc += 1
            agg["accepted"] += acc
            step = min(acc + 1, len(seq) - L)
        agg["tokens"] += step
        L += step
    assert agg["tokens"] == len(seq) - st.ctx0
    return agg


def finish(agg):
    r = agg["rounds"]
    cov = agg["draft_rounds"] / r if r else 0.0
    # scale s on draft-round c(N) that would make speedup 1.10:
    # tokens / ((cost-draft_cost) + s*draft_cost) = 1.10
    nodraft = agg["cost"] - agg["draft_cost"]
    flip = ((agg["tokens"] / 1.10 - nodraft) / agg["draft_cost"]
            if agg["draft_cost"] else None)
    return {**agg, "coverage": cov,
            "alpha": agg["accepted"] / agg["drafted"] if agg["drafted"] else 0.0,
            "tok_per_round": agg["tokens"] / r if r else 0.0,
            "mean_cost": agg["cost"] / r if r else 0.0,
            "speedup": agg["tokens"] / agg["cost"] if agg["cost"] else 0.0,
            "flip_scale_to_1p10": flip,
            "mean_match_len": (agg["match_sum"] / agg["draft_rounds"]
                               if agg["draft_rounds"] else 0.0)}


def configs():
    """(label, family, policy) — policy(st, L) -> draft tuple."""
    out = []
    for m in (2, 3, 4, 5):
        for k in range(1, 8):
            out.append((f"fixed_m{m}_k{k}", "fixed",
                        lambda st, L, m=m, k=k:
                        st.info[L][1][:k] if st.info[L][0] >= m else ()))
            out.append((f"chain_m{m}_k{k}", "chain",
                        lambda st, L, m=m, k=k: st.chain_draft(L, m)[:k]))
            out.append((f"agree_m{m}_k{k}", "agree",
                        lambda st, L, m=m, k=k:
                        st.info[L][1][:k]
                        if st.info[L][0] >= m and st.info[L][2] else ()))
    for m in (2, 3, 4, 5):
        for T in range(3, 11):
            for K in range(2, 8):
                kk = lambda L, st, T=T, K=K: 1 if st.info[L][0] < T else K
                out.append((f"adaptT_m{m}_T{T}_K{K}", "adapt",
                            lambda st, L, m=m, kk=kk:
                            st.info[L][1][:kk(L, st)]
                            if st.info[L][0] >= m else ()))
                out.append((f"chainadaptT_m{m}_T{T}_K{K}", "chain_adapt",
                            lambda st, L, m=m, kk=kk:
                            st.chain_draft(L, m)[:kk(L, st)]))
                out.append((f"agreeadaptT_m{m}_T{T}_K{K}", "agree_adapt",
                            lambda st, L, m=m, kk=kk:
                            st.info[L][1][:kk(L, st)]
                            if st.info[L][0] >= m and st.info[L][2] else ()))
        for K in range(2, 8):
            for d in range(0, 5):
                out.append((f"adaptR_m{m}_K{K}_d{d}", "adapt",
                            lambda st, L, m=m, K=K, d=d:
                            st.info[L][1][:min(K, max(1, st.info[L][0] - d))]
                            if st.info[L][0] >= m else ()))
    for m in (2, 3, 4, 5):
        out.append((f"oracle_gate_m{m}_k1", "oracle",
                    lambda st, L, m=m:
                    st.info[L][1][:1]
                    if st.info[L][0] >= m and st.info[L][1]
                    and st.info[L][1][0] == st.seq[L] else ()))

        def oracle_k(st, L, m=m):
            if st.info[L][0] < m or not st.info[L][1]:
                return ()
            d = st.info[L][1]
            acc = 0
            while acc < len(d) and L + acc < len(st.seq) \
                    and d[acc] == st.seq[L + acc]:
                acc += 1
            return d[:max(1, acc)]
        out.append((f"oracle_k_m{m}", "oracle", oracle_k))
    return out


def main():
    streams = {}
    for name in GEN:
        p, g = parse_stream(os.path.join(RAW, f"gen_{name}.txt"))
        if g and g[-1] in (151645, 151643):
            g = g[:-1]
        streams[name] = Stream(p + g, len(p))
    for name in REPO_S169:
        p, _ = parse_stream(os.path.join(RAW, f"tok_{name}.txt"))
        streams[name] = Stream(p, 64)

    # audit: longest_match vs naive at every gen position + chain steps
    audit_bad = 0
    for name in GEN:
        st = streams[name]
        for L in range(st.ctx0, len(st.seq)):
            if longest_match(st.seq, L) != naive_longest(st.seq, L):
                audit_bad += 1
            ext = st.chain_draft(L, 2)
            for i in range(len(ext)):
                if longest_match(st.seq, L, ext[:i]) != \
                        naive_longest(st.seq, L, ext[:i]):
                    audit_bad += 1
    print(f"audit longest_match vs naive mismatches: {audit_bad}")

    cfgs = configs()
    per_stream = {n: {} for n in streams}
    fam = {}
    for label, family, pol in cfgs:
        fam[label] = family
        for n, st in streams.items():
            per_stream[n][label] = simulate(st, pol)

    pooled = {}
    for gname, names in GROUPS.items():
        pooled[gname] = {}
        for label, _, _ in cfgs:
            agg = {f: sum(per_stream[n][label][f] for n in names)
                   for f in ("rounds", "draft_rounds", "drafted",
                             "accepted", "tokens", "cost",
                             "draft_cost", "match_sum")}
            pooled[gname][label] = finish(agg)

    lines = []
    def emit(s=""):
        lines.append(s)
        print(s)

    emit(f"configs={len(cfgs)} audit_bad={audit_bad} "
         f"gen_tokens={pooled['pooled_gen']['fixed_m2_k1']['tokens']} "
         f"copy_tokens={pooled['copy_json']['fixed_m2_k1']['tokens']}")
    emit("replication (s426: pooled best 1.007 m5k1, copy best 1.058 m3k1):")
    for g in ("pooled_gen", "copy_json"):
        for lab in ("fixed_m5_k1", "fixed_m3_k1", "fixed_m2_k4"):
            r = pooled[g][lab]
            emit(f"  {g} {lab}: speedup={r['speedup']:.4f} "
                 f"tpr={r['tok_per_round']:.4f} cov={r['coverage']:.3f} "
                 f"alpha={r['alpha']:.3f}")

    families = sorted(set(fam.values()))
    best = {}
    for g in GROUPS:
        emit(f"\n[{g}] best per family:")
        for f in families:
            lab = max((l for l in fam if fam[l] == f),
                      key=lambda l: pooled[g][l]["speedup"])
            r = pooled[g][lab]
            best[(g, f)] = lab
            emit(f"  {f:12s} {lab:28s} speedup={r['speedup']:.4f} "
                 f"tpr={r['tok_per_round']:.4f} cov={r['coverage']:.3f} "
                 f"alpha={r['alpha']:.3f} flip_scale={r['flip_scale_to_1p10']}")
    # overall implementable best on copy + its pooled value (gate)
    impl = [l for l in fam if fam[l] != "oracle"]
    for g in ("copy_json", "pooled_gen"):
        lab = max(impl, key=lambda l: pooled[g][l]["speedup"])
        r, rp = pooled[g][lab], pooled["pooled_gen"][lab]
        emit(f"\nbest implementable [{g}]: {lab} speedup={r['speedup']:.4f} "
             f"tpr={r['tok_per_round']:.4f} cov={r['coverage']:.3f} "
             f"alpha={r['alpha']:.3f} mean_cost={r['mean_cost']:.4f} "
             f"flip_scale_to_1.10={r['flip_scale_to_1p10']:.4f}; "
             f"same config pooled_gen speedup={rp['speedup']:.4f}")
    emit("\nchain vs fixed at matched (m,k), speedup diff:")
    for g in ("pooled_gen", "copy_json"):
        diffs = [(pooled[g][f"chain_m{m}_k{k}"]["speedup"]
                  - pooled[g][f"fixed_m{m}_k{k}"]["speedup"],
                  pooled[g][f"chain_m{m}_k{k}"]["tok_per_round"]
                  - pooled[g][f"fixed_m{m}_k{k}"]["tok_per_round"], m, k)
                 for m in (2, 3, 4, 5) for k in range(1, 8)]
        emit(f"  {g}: speedup diff min={min(d[0] for d in diffs):+.4f} "
             f"max={max(d[0] for d in diffs):+.4f}; tpr diff "
             f"min={min(d[1] for d in diffs):+.4f} max={max(d[1] for d in diffs):+.4f}")
    emit("\nagreement gate k=1 copy_json vs ungated:")
    for m in (2, 3, 4, 5):
        a, u = pooled["copy_json"][f"agree_m{m}_k1"], pooled["copy_json"][f"fixed_m{m}_k1"]
        emit(f"  m{m}: alpha {u['alpha']:.3f}->{a['alpha']:.3f} "
             f"cov {u['coverage']:.3f}->{a['coverage']:.3f} "
             f"speedup {u['speedup']:.4f}->{a['speedup']:.4f}")
    emit("\noracle ceilings:")
    for g in ("copy_json", "pooled_gen"):
        for lab in [l for l in fam if fam[l] == "oracle"]:
            r = pooled[g][lab]
            emit(f"  {g} {lab}: speedup={r['speedup']:.4f} "
                 f"tpr={r['tok_per_round']:.4f} cov={r['coverage']:.3f}")

    with open(os.path.join(HERE, "results.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump({"audit_bad": audit_bad, "families": fam,
                   "pooled": pooled}, fh, indent=1)


if __name__ == "__main__":
    main()
