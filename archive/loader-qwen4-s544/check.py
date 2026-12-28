#!/usr/bin/env python3
"""s544 gate: synthetic qwen4exp GGUFs (s114 builder, zero weights,
in-memory, no download) vs qwen4_engine_plan.plan_engine.
Run: python3 -I loader-qwen4-s544/check.py"""
import importlib.util
import os
import re
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from qwen4_engine_plan import Qwen4Error, plan_engine, validate  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s114check", os.path.join(_HERE, "..", "loader-qwen4", "check.py"))
s114 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s114)
base_md, base_tensors, build, ple_md = (s114.base_md, s114.base_tensors,
                                        s114.build, s114.ple_md)
H, VOCAB, Q4_K, Q5_K, Q6_K, Q8_0, F32 = (s114.H, s114.VOCAB, s114.Q4_K,
                                          s114.Q5_K, s114.Q6_K,
                                          s114.Q8_0, s114.F32)

CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


def tensor_bytes(dims, tid):
    be, bb = s114.BLOCK[tid]
    size = (dims[0] // be) * bb
    for d in dims[1:]:
        size *= d
    return size


def expect_active(tensors, n_layer=8, used=2, count=8, tied=True,
                  ple_heads=0, ple_dim=0):
    """Independent decode-active recomputation from dims/types."""
    total = 0
    for name, (dims, tid) in tensors.items():
        size = tensor_bytes(dims, tid)
        m = re.match(r"blk\.(\d+)\.", name)
        if m and int(m.group(1)) >= n_layer:
            continue
        if name.endswith("_exps.weight"):
            total += size // count * used
        elif name == "per_layer_token_embd.weight":
            total += ple_heads * ple_dim * 4  # F32 gathered rows
        elif name == "token_embd.weight" and not tied:
            total += size // VOCAB
        else:
            total += size
    return total


def reject_plan(substr, data, **kw):
    try:
        plan_engine(data, **kw)
    except Qwen4Error as e:
        assert substr in str(e), f"{substr!r} not in error {e!r}"
        return str(e)
    raise AssertionError(f"silent plan, expected reject naming {substr!r}")


@case("H1 base fused MoE binds once, dispatches, repack+mmap=total")
def _():
    tensors = base_tensors()
    p = plan_engine(build(base_md(), tensors))
    assert sorted(b.name for b in p.bindings) == sorted(tensors)
    assert len({b.name for b in p.bindings}) == len(tensors)
    kernels = {b.kernel for b in p.bindings}
    assert kernels <= {"f32_param", "f32_matvec", "q4k_matvec",
                       "q6k_matvec", "q4k_expert_matvec",
                       "q6k_expert_matvec", "embedding_gather",
                       "logits_matvec", "ple_gather"}, kernels
    assert {"q4k_expert_matvec", "q6k_expert_matvec",
            "logits_matvec"} <= kernels, kernels
    assert not any(b.blocked for b in p.bindings)
    assert p.repack_bytes + p.mmap_bytes == p.total_weight_bytes
    assert {b.name for b in p.bindings if b.load_mode == "repack"} == \
        {n for n, (_, tid) in tensors.items() if tid in (Q4_K, Q6_K)}
    by_name = {b.name: b for b in p.bindings}
    assert by_name["token_embd.weight"].kernel == "logits_matvec"  # tied
    print(f"  bindings={len(p.bindings)} kernels={sorted(kernels)} "
          f"total={p.total_weight_bytes} repack={p.repack_bytes} "
          f"manifest={p.manifest_sha256[:12]}")


@case("H2 Q5_K+Q8_0 strict rejects named, allow_missing flags blocked")
def _():
    tensors = base_tensors()
    tensors["output.weight"] = ((H, VOCAB), Q8_0)
    tensors["blk.0.attn_qkv_gate.weight"] = ((H, 768), Q5_K)
    data = build(base_md(), tensors)
    cfg = validate(data)  # validator accepts; fence is this layer's
    assert cfg.kernel_missing == ("Q5_K", "Q8_0")
    err = reject_plan("Q5_K (s321)", data)
    assert "Q8_0 (s322)" in err, err
    p = plan_engine(data, allow_missing=True)
    blocked = {b.name: b.kernel for b in p.bindings if b.blocked}
    assert blocked == {"output.weight": "logits_matvec",
                       "blk.0.attn_qkv_gate.weight": "q5k_matvec"}, blocked
    assert all(b.load_mode == "mmap" for b in p.bindings if b.blocked)
    by_name = {b.name: b for b in p.bindings}
    assert by_name["token_embd.weight"].kernel == "embedding_gather"
    print(f"  strict error: {err[:80]}... blocked={blocked}")


@case("H3 decode active bytes exact (base / PLE+MTP / untied / dense)")
def _():
    base = base_tensors()
    p = plan_engine(build(base_md(), base))
    assert p.decode_active_bytes == expect_active(base)
    assert p.decode_active_bytes < p.total_weight_bytes

    md = base_md(); md.update(ple_md())
    md.update({"qwen4exp.block_count": 9,
               "qwen4exp.nextn_predict_layers": 1,
               "qwen4exp.attention.compress_ratios":
                   [0, 0, 0, 4, 0, 0, 0, 4, 4],
               "qwen4exp.expert_feed_forward_length": [s114.FEXP] * 9})
    ple_mtp = base_tensors(ple=True, mtp=1)
    p2 = plan_engine(build(md, ple_mtp))
    assert p2.decode_active_bytes == expect_active(
        ple_mtp, ple_heads=4, ple_dim=64)
    assert p2.dormant_weight_bytes > 0
    assert all(b.active_bytes == 0 for b in p2.bindings if b.layer >= 8)
    # PLE trunk+gathered rows add; MTP adds exactly 0 over PLE-only.
    md_ple = base_md(); md_ple.update(ple_md())
    p_ple = plan_engine(build(md_ple, base_tensors(ple=True)))
    assert p2.decode_active_bytes == p_ple.decode_active_bytes
    assert p_ple.decode_active_bytes > p.decode_active_bytes

    untied = base_tensors()
    untied["output.weight"] = ((H, VOCAB), Q6_K)
    p3 = plan_engine(build(base_md(), untied))
    assert p3.decode_active_bytes == expect_active(untied, tied=False)

    md_dense = base_md()
    for k in ("qwen4exp.expert_count", "qwen4exp.expert_used_count",
              "qwen4exp.expert_feed_forward_length",
              "qwen4exp.expert_shared_feed_forward_length"):
        del md_dense[k]
    dense = base_tensors(moe=False)
    p4 = plan_engine(build(md_dense, dense))
    assert p4.decode_active_bytes == p4.total_weight_bytes \
        == p4.active_weight_bytes
    print(f"  active base={p.decode_active_bytes} "
          f"ple+mtp={p2.decode_active_bytes} untied={p3.decode_active_bytes} "
          f"dense={p4.decode_active_bytes} total_base={p.total_weight_bytes}")


@case("H4 shard partition exact/balanced/order-independent, N fence")
def _():
    tensors = base_tensors(mtp=1)
    md = base_md()
    md.update({"qwen4exp.block_count": 9,
               "qwen4exp.nextn_predict_layers": 1,
               "qwen4exp.attention.compress_ratios":
                   [0, 0, 0, 4, 0, 0, 0, 4, 4],
               "qwen4exp.expert_feed_forward_length": [s114.FEXP] * 9})
    data = build(md, tensors)
    active_names = {n for n in tensors
                    if not n.startswith("blk.8.")}
    for n in (1, 2, 4, 8):
        p = plan_engine(data, shards=n)
        names = [nm for s in p.shards for nm in s.names]
        assert sorted(names) == sorted(active_names), n
        assert sum(s.byte_size for s in p.shards) \
            == p.active_weight_bytes, n
        largest = max(b.byte_size for b in p.bindings if b.layer < 8)
        bound = -(-p.active_weight_bytes // n) + largest
        assert max(s.byte_size for s in p.shards) <= bound, n
        assert set(p.dormant_names) == set(tensors) - active_names
        assert not (set(names) & set(p.dormant_names))
    p1 = plan_engine(data, shards=4)
    shuffled = dict(reversed(list(tensors.items())))
    p2 = plan_engine(build(md, shuffled), shards=4)
    assert p1.shards == p2.shards
    assert p1.manifest_sha256 == p2.manifest_sha256
    assert plan_engine(data, shards=4) == p1
    for bad in (0, -1, 65, "4", 2.5):
        reject_plan("shards=", data, shards=bad)
    print(f"  shard bytes N=4: {[s.byte_size for s in p1.shards]} "
          f"dormant={len(p1.dormant_names)} tensors")


@case("H5 40-layer shape plans, 30L/10F, active identity holds")
def _():
    md = base_md()
    md.update({"qwen4exp.block_count": 40,
               "qwen4exp.attention.compress_ratios":
                   [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]})
    tensors = base_tensors(n_layer=40)
    p = plan_engine(build(md, tensors), shards=8)
    assert p.config.n_layer == 40
    assert sum(p.config.recurrent) == 30
    assert len(p.config.recurrent) - sum(p.config.recurrent) == 10
    stacks = [b for b in p.bindings if b.role.endswith("_exps")]
    assert len(stacks) == 40 * 2  # gate_up + down per layer, fused
    assert p.decode_active_bytes == expect_active(tensors, n_layer=40)
    assert sum(s.byte_size for s in p.shards) == p.active_weight_bytes
    print(f"  bindings={len(p.bindings)} total={p.total_weight_bytes} "
          f"active={p.decode_active_bytes} "
          f"ratio={p.decode_active_bytes / p.total_weight_bytes:.3f}")


@case("H6 invalid arch propagates named; plan cost < 1s [VM t1]")
def _():
    md = base_md(); md["general.architecture"] = "qwen3"
    reject_plan("qwen3", build(md, base_tensors()))
    data = build(base_md(), base_tensors())
    times = []
    for _i in range(21):
        t0 = time.perf_counter()
        plan_engine(data)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    assert med < 1.0, med
    print(f"  plan median {med * 1000:.2f} ms over 21, "
          f"loadavg={os.getloadavg()}")


def main():
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001 - gate reports, then exits 1
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(CASES) - failed}/{len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
