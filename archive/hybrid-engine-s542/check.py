#!/usr/bin/env python3
"""s542 gate: synthetic hybrid stack, hypotheses in README.md [VM t1]."""
import copy
import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_engine import EngineConfig, HybridEngine, HybridEngineError

CFG = EngineConfig()
PROMPT = [3, 17, 42, 5, 90, 11, 64, 28, 7, 55, 81, 19]
FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAIL.append(name)


def mat(rng, rows, cols, scale=None):
    s = scale if scale is not None else 0.7 / math.sqrt(cols)
    return [[rng.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]


def norm(rng, n):
    return [1.0 + rng.gauss(0.0, 0.1) for _ in range(n)]


def make_tensors(cfg, fused=False, untied=False, seed=542):
    rng = random.Random(seed)
    h, ffn, d = cfg.h, cfg.ffn, cfg.head_dim
    nv = cfg.hybrid.nv
    t = {"token_embd.weight": mat(rng, cfg.vocab, h, 0.5),
         "output_norm.weight": norm(rng, h)}
    if untied:
        t["output.weight"] = mat(rng, cfg.vocab, h)
    for i, kind in enumerate(cfg.layer_kinds()):
        p = f"blk.{i}."
        t[p + "attn_norm.weight"] = norm(rng, h)
        t[p + "post_attention_norm.weight"] = norm(rng, h)
        t[p + "ffn_gate.weight"] = mat(rng, ffn, h)
        t[p + "ffn_up.weight"] = mat(rng, ffn, h)
        t[p + "ffn_down.weight"] = mat(rng, h, ffn)
        if kind == "L":
            qkv = mat(rng, cfg.conv_dim, h)
            gate = mat(rng, cfg.value_dim, h)
            beta = mat(rng, nv, h, 0.3)
            alpha = mat(rng, nv, h, 0.3)
            if fused:
                t[p + "attn_qkv_gate.weight"] = qkv + gate
                t[p + "ssm_beta_alpha.weight"] = beta + alpha
            else:
                t[p + "attn_qkv.weight"] = qkv
                t[p + "attn_gate.weight"] = gate
                t[p + "ssm_beta.weight"] = beta
                t[p + "ssm_alpha.weight"] = alpha
            t[p + "ssm_conv1d.weight"] = mat(rng, cfg.conv_dim,
                                             cfg.hybrid.conv_k, 0.4)
            t[p + "ssm_dt.bias"] = [rng.gauss(0, 0.1) for _ in range(nv)]
            t[p + "ssm_a"] = [-math.exp(rng.gauss(0, 0.5))
                              for _ in range(nv)]
            t[p + "ssm_norm.weight"] = norm(rng, cfg.hybrid.dv)
            t[p + "ssm_out.weight"] = mat(rng, h, cfg.value_dim)
        else:
            q = mat(rng, 2 * cfg.nq * d, h)
            k = mat(rng, cfg.nkv * d, h)
            v = mat(rng, cfg.nkv * d, h)
            if fused:
                t[p + "attn_qkv.weight"] = q + k + v
            else:
                t[p + "attn_q.weight"] = q
                t[p + "attn_k.weight"] = k
                t[p + "attn_v.weight"] = v
            t[p + "attn_output.weight"] = mat(rng, h, cfg.nq * d)
            t[p + "attn_q_norm.weight"] = norm(rng, d)
            t[p + "attn_k_norm.weight"] = norm(rng, d)
    return t


def maxdiff(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def main():
    t0 = time.perf_counter()
    tensors = make_tensors(CFG)

    # H1 prefill == decode == greedy re-feed
    gen, logits_gen = HybridEngine(CFG, tensors).generate(PROMPT, 8)
    e = HybridEngine(CFG, tensors)
    logits_step = [e.step(i) for i in PROMPT + gen]
    e2 = HybridEngine(CFG, tensors)
    logits_prefill = e2.prefill(PROMPT + gen)
    check("H1", maxdiff(logits_gen, logits_step) == 0.0
          and maxdiff(logits_gen, logits_prefill) == 0.0,
          f"gen={gen} diff=0.0 positions={len(logits_gen)}")

    # H2 snapshot/restore + negative controls
    base = HybridEngine(CFG, tensors)
    base_logits = base.prefill(PROMPT)
    part = HybridEngine(CFG, tensors)
    part.prefill(PROMPT[:7])
    snap = part.snapshot()
    rest = HybridEngine(CFG, tensors)
    rest.restore(snap)
    tail = rest.prefill(PROMPT[7:])
    ok = maxdiff(tail, base_logits[7:]) == 0.0
    snap_conv = copy.deepcopy(snap)
    for w, st in zip(rest.layers, snap_conv["state"]):
        if w["kind"] == "L":
            st.window = [[0.0] * CFG.conv_dim
                         for _ in range(CFG.hybrid.conv_k - 1)]
    bad = HybridEngine(CFG, tensors)
    bad.restore(snap_conv)
    d_conv = maxdiff(bad.prefill(PROMPT[7:]), base_logits[7:])
    snap_pos = copy.deepcopy(snap)
    snap_pos["pos"] = 0
    bad2 = HybridEngine(CFG, tensors)
    bad2.restore(snap_pos)
    d_pos = maxdiff(bad2.prefill(PROMPT[7:]), base_logits[7:])
    check("H2", ok and d_conv > 1e-6 and d_pos > 1e-6,
          f"restore diff=0.0 conv-zeroed diff={d_conv:.3e} "
          f"pos-reset diff={d_pos:.3e}")

    # H3 fused == separate (same seed => same underlying weights)
    fused_logits = HybridEngine(
        CFG, make_tensors(CFG, fused=True)).prefill(PROMPT)
    check("H3", maxdiff(fused_logits, base_logits) == 0.0,
          "fused-vs-separate diff=0.0")

    # H4 causality + carried state
    mut = list(PROMPT)
    mut[5] = (mut[5] + 1) % CFG.vocab
    mut_logits = HybridEngine(CFG, tensors).prefill(mut)
    pre = maxdiff(mut_logits[:5], base_logits[:5])
    at = maxdiff(mut_logits[5:6], base_logits[5:6])
    mut0 = [(PROMPT[0] + 1) % CFG.vocab] + PROMPT[1:]
    last = maxdiff(HybridEngine(CFG, tensors).prefill(mut0)[-1:],
                   base_logits[-1:])
    check("H4", pre == 0.0 and at > 1e-6 and last > 1e-6,
          f"pre diff=0.0 at-t diff={at:.3e} token0->last diff={last:.3e}")

    # H5 schedule + state budget
    kinds = CFG.layer_kinds()
    e5 = HybridEngine(CFG, tensors)
    counts = []
    for i in PROMPT:
        e5.step(i)
        counts.append((e5.allocated_state_floats(),
                       CFG.state_floats(e5.pos)))
    check("H5", kinds == tuple("LLLFLLLF")
          and all(a == b for a, b in counts),
          f"kinds={''.join(kinds)} state@{len(PROMPT)}="
          f"{counts[-1][0]} floats formula={counts[-1][1]}")

    # H6 strict adapter rejects
    def rejects(mutate, cfg=CFG):
        t = copy.deepcopy(tensors)
        mutate(t)
        try:
            HybridEngine(cfg, t)
        except HybridEngineError as ex:
            return str(ex)
        return None

    cases = {
        "missing": lambda t: t.pop("blk.0.ssm_a"),
        "extra": lambda t: t.__setitem__("blk.0.ffn_norm.weight",
                                         [1.0] * CFG.h),
        "wrong-shape": lambda t: t.__setitem__(
            "blk.3.attn_q.weight", t["blk.3.attn_q.weight"][:-1]),
        "fused+separate-linear": lambda t: t.__setitem__(
            "blk.0.attn_qkv_gate.weight",
            t["blk.0.attn_qkv.weight"] + t["blk.0.attn_gate.weight"]),
        "fused+separate-beta": lambda t: t.__setitem__(
            "blk.0.ssm_beta_alpha.weight",
            t["blk.0.ssm_beta.weight"] + t["blk.0.ssm_alpha.weight"]),
        "fused+separate-full": lambda t: t.__setitem__(
            "blk.3.attn_qkv.weight",
            t["blk.3.attn_q.weight"] + t["blk.3.attn_k.weight"]
            + t["blk.3.attn_v.weight"]),
        "linear-set-on-full": lambda t: t.__setitem__(
            "blk.3.ssm_a", [-1.0] * CFG.hybrid.nv),
        "full-set-on-linear": lambda t: t.__setitem__(
            "blk.0.attn_q_norm.weight", [1.0] * CFG.head_dim),
    }
    msgs = {name: rejects(fn) for name, fn in cases.items()}
    try:
        EngineConfig(rope_sections=(2, 1, 0, 1))
        msgs["rope-section-4th"] = None
    except HybridEngineError as ex:
        msgs["rope-section-4th"] = str(ex)
    check("H6", all(msgs.values()),
          f"{sum(bool(v) for v in msgs.values())}/{len(msgs)} named "
          f"rejects: " + "; ".join(f"{k}={v}" for k, v in msgs.items()))

    # H7 reset + isolation
    e7 = HybridEngine(CFG, tensors)
    e7.prefill(PROMPT)
    e7.reset()
    reset_logits = e7.prefill(PROMPT)
    other = [9, 9, 1, 50, 33, 77, 2, 60, 14, 88, 40, 21]
    a, b = HybridEngine(CFG, tensors), HybridEngine(CFG, tensors)
    la, lb = [], []
    for x, y in zip(PROMPT, other):
        la.append(a.step(x))
        lb.append(b.step(y))
    solo_b = HybridEngine(CFG, tensors).prefill(other)
    check("H7", maxdiff(reset_logits, base_logits) == 0.0
          and maxdiff(la, base_logits) == 0.0
          and maxdiff(lb, solo_b) == 0.0,
          "reset/interleaved diff=0.0")

    # H8 finite/deterministic/cost (+ untied smoke)
    untied_logits = HybridEngine(
        CFG, make_tensors(CFG, untied=True)).prefill(PROMPT)
    finite = all(math.isfinite(v) for row in logits_gen for v in row)
    finite = finite and all(math.isfinite(v)
                            for row in untied_logits for v in row)
    repeat = HybridEngine(CFG, tensors).prefill(PROMPT)
    e8 = HybridEngine(CFG, tensors)
    e8.prefill(PROMPT)
    times = []
    for tok in gen:
        s = time.perf_counter()
        e8.step(tok)
        times.append((time.perf_counter() - s) * 1e3)
    med = statistics.median(times)
    check("H8", finite and maxdiff(repeat, base_logits) == 0.0
          and all(0 <= g < CFG.vocab for g in gen) and med < 50.0,
          f"finite untied-ok repeat diff=0.0 median step "
          f"{med:.2f} ms [VM t1]")

    print(f"total {time.perf_counter() - t0:.2f}s "
          f"{'ALL PASS' if not FAIL else 'FAILURES ' + str(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
