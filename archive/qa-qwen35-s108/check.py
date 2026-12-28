#!/usr/bin/env python3
"""s108 gate: synthetic Qwen3.5 QA/correctness vs oracle + bench.

Run: python3 -I qa-qwen35-s108/check.py
Exit 0 iff H1-H7 hold and every H6 mutation is caught (README).
Writes results.txt beside this file. No download, no model file.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle  # noqa: E402
from candidate import MUTATIONS, Candidate  # noqa: E402
from synth import (Config, make_weights, qa_prompts, to_full_fused,  # noqa: E402
                   to_separate)

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = []
FAILURES = []


def log(s=""):
    print(s)
    LINES.append(s)


def verdict(name, ok, detail):
    log(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILURES.append(name)
    return ok


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def main():
    cfg = Config()
    w = make_weights(cfg)
    prompts = qa_prompts(cfg)
    n_gen = 16
    log(f"s108 synthetic Qwen3.5 QA vs oracle [VM t1] loadavg="
        f"{os.getloadavg()[0]:.2f} cfg h={cfg.h} layers={cfg.n_layer} "
        f"kinds={''.join('L' if r else 'F' for r in cfg.recurrent)} "
        f"nq={cfg.nq} nkv={cfg.nkv} d={cfg.head_dim} rope={cfg.rope_dim} "
        f"sections={cfg.sections} ssm state={cfg.state} n_k={cfg.n_k} "
        f"n_v={cfg.n_v} conv_k={cfg.conv_k} vocab={cfg.vocab}")

    # H1: QA greedy vs oracle.
    passed, agree, total, worst, min_margin = 0, 0, 0, 0.0, np.inf
    for name, prompt in prompts:
        o_ids, o_logits = oracle.greedy(cfg, w, prompt, n_gen)
        c_ids, c_logits = Candidate(cfg, w).greedy(prompt, n_gen)
        diff = max(maxdiff(a, b) for a, b in zip(o_logits, c_logits))
        worst = max(worst, diff)
        for lg in o_logits:
            top = np.partition(lg, -2)[-2:]
            min_margin = min(min_margin, float(top[1] - top[0]))
        agree += sum(a == b for a, b in zip(o_ids, c_ids))
        total += n_gen
        ok = o_ids == c_ids and diff <= 1e-9
        passed += ok
        sha = hashlib.sha256(bytes(c_ids)).hexdigest()[:12]
        log(f"  {name} len={len(prompt)} pass={int(ok)} "
            f"maxdiff={diff:.3e} gen_sha={sha} ids={c_ids}")
    verdict("H1 QA", passed == len(prompts) and agree == total,
            f"{passed}/{len(prompts)} prompts, gen agree {agree}/{total}, "
            f"worst max|logit diff|={worst:.3e} (gate 1e-9), "
            f"min oracle top1 margin={min_margin:.3e}"
            + ("  WARNING margin<1e-6" if min_margin < 1e-6 else ""))

    # H2: prefill = decode = chunked, logits + hybrid state.
    prompt = prompts[4][1]  # 40 tokens
    ref = Candidate(cfg, w)
    ref_logits = ref.step(prompt)
    variants = {}
    dec = Candidate(cfg, w)
    variants["decode1"] = (np.vstack([dec.step([t]) for t in prompt]), dec)
    for chunk in (1, 3, 7):
        cand = Candidate(cfg, w)
        outs = [cand.step(prompt[j:j + chunk])
                for j in range(0, len(prompt), chunk)]
        variants[f"chunk{chunk}"] = (np.vstack(outs), cand)
    h2_worst = 0.0
    for name, (logits, cand) in variants.items():
        h2_worst = max(h2_worst, maxdiff(logits, ref_logits))
        for key, arr in ref.state_arrays().items():
            h2_worst = max(h2_worst,
                           maxdiff(arr, cand.state_arrays()[key]))
    verdict("H2 prefill=decode=chunked", h2_worst <= 1e-12,
            f"worst logits/state diff={h2_worst:.3e} (gate 1e-12) "
            f"over {list(variants)}")

    # H3: snapshot/restore branches vs oracle, no aliasing.
    base_prompt, cont_a, cont_b = prompt[:20], [3, 1, 4, 1, 5, 9], [2, 7, 1, 8]
    cand = Candidate(cfg, w)
    cand.step(base_prompt)
    snap = cand.snapshot()
    logits_a = cand.step(cont_a)
    state_a = {k: v.copy() for k, v in cand.state_arrays().items()}
    cand.restore(snap)
    logits_b = cand.step(cont_b)
    cand.restore(snap)
    logits_a2 = cand.step(cont_a)
    o_a = np.array(oracle.logits_all(cfg, w, base_prompt + cont_a)[-len(cont_a):])
    o_b = np.array(oracle.logits_all(cfg, w, base_prompt + cont_b)[-len(cont_b):])
    h3 = max(maxdiff(logits_a, o_a), maxdiff(logits_b, o_b),
             maxdiff(logits_a, logits_a2),
             max(maxdiff(state_a[k], cand.state_arrays()[k])
                 for k in state_a))
    verdict("H3 snapshot/restore", h3 <= 1e-12,
            f"worst branch/state diff={h3:.3e} (gate 1e-12)")

    # H4: causality in both implementations.
    alt = prompt[:-1] + [(prompt[-1] + 1) % cfg.vocab]
    o1 = np.array(oracle.logits_all(cfg, w, prompt))
    o2 = np.array(oracle.logits_all(cfg, w, alt))
    c1 = Candidate(cfg, w).step(prompt)
    c2 = Candidate(cfg, w).step(alt)
    early = max(maxdiff(o1[:-1], o2[:-1]), maxdiff(c1[:-1], c2[:-1]))
    late = min(maxdiff(o1[-1], o2[-1]), maxdiff(c1[-1], c2[-1]))
    verdict("H4 causality", early <= 1e-12 and late > 1e-6,
            f"earlier diff={early:.3e} (gate 1e-12), "
            f"last diff={late:.3e} (gate >1e-6)")

    # H5: layout equivalence + untied head.
    sep = to_separate(cfg, w)
    full_fused = to_full_fused(cfg, w)
    both_sep_fused = to_full_fused(cfg, sep)
    h5 = 0.0
    for variant in (sep, full_fused, both_sep_fused):
        h5 = max(h5, maxdiff(Candidate(cfg, variant).step(prompt),
                             ref_logits))
    w_untied = make_weights(cfg, tied=False)
    o_u = np.array(oracle.logits_all(cfg, w_untied, prompt))
    c_u = Candidate(cfg, w_untied).step(prompt)
    h5 = max(h5, maxdiff(o_u, c_u))
    verdict("H5 layouts+untied", h5 <= 1e-12,
            f"worst diff={h5:.3e} (gate 1e-12) separate/full-fused/"
            f"both/untied-vs-oracle")

    # H6: mutations must be caught.
    o_all = [np.array(oracle.logits_all(cfg, w, p)) for _, p in prompts]
    for mut in sorted(MUTATIONS):
        diff = 0.0
        for (_, p), o_logits in zip(prompts, o_all):
            diff = max(diff, maxdiff(
                Candidate(cfg, w, {mut}).step(p), o_logits))
        verdict(f"H6 mutation {mut}", diff > 1e-3,
                f"max|logit diff| vs oracle={diff:.3e} (gate >1e-3)")

    # H7: IMRoPE distinct positions; text positions reduce to NEOX.
    pos4 = [(t, t // 3, t % 5, 0) for t in range(len(prompt))]
    o_pos = np.array(oracle.logits_all(cfg, w, prompt, pos4))
    c_pos = Candidate(cfg, w).step(prompt, pos4)
    c_text = Candidate(cfg, w).step(
        prompt, [(t, t, t, t) for t in range(len(prompt))])
    h7 = maxdiff(o_pos, c_pos)
    text_diff = maxdiff(c_text, ref_logits)
    pos_effect = maxdiff(c_pos, ref_logits)
    verdict("H7 IMRoPE", h7 <= 1e-12 and text_diff <= 1e-12
            and pos_effect > 1e-6,
            f"distinct-pos diff={h7:.3e} (gate 1e-12), text==default "
            f"{text_diff:.3e}, distinct-vs-text effect={pos_effect:.3e}")

    # H8: synthetic bench (sanity only, not a Qwen3.5 speed claim).
    bench_tokens = [int(x) for x in
                    np.random.default_rng(7).integers(0, cfg.vocab, 128)]

    def timeit(fn, reps=3):
        best = np.inf
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    t_cand = timeit(lambda: Candidate(cfg, w).step(bench_tokens))
    t_oracle = timeit(lambda: oracle.logits_all(cfg, w, bench_tokens))
    cand_tps, oracle_tps = 128 / t_cand, 128 / t_oracle
    verdict("H8 bench sanity", cand_tps > oracle_tps,
            f"[VM t1 synthetic h={cfg.h}] candidate prefill "
            f"{cand_tps:.0f} tok/s, oracle {oracle_tps:.0f} tok/s, "
            f"ratio {cand_tps / oracle_tps:.2f}x (hypothesis >=3x, "
            f"reported not gated; NOT comparable to ggml/real model)")

    log(f"RESULT {'PASS' if not FAILURES else 'FAIL ' + str(FAILURES)}")
    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
