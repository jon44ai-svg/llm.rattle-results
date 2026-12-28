#!/usr/bin/env python3
"""s543 gate: synthetic qwen4exp GGUFs (s110 builder, zero weights,
in-memory, no download) vs qwen38_engine_plan.plan_engine.
Run: python3 -I loader-qwen38-s543/check.py"""
import importlib.util
import os
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from qwen38_engine_plan import Qwen38Error, plan_engine, validate  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s110check", os.path.join(_HERE, "..", "loader-qwen38", "check.py"))
s110 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s110)
base_md, base_tensors, build = s110.base_md, s110.base_tensors, s110.build
H, VOCAB, Q6_K, F32 = s110.H, s110.VOCAB, s110.Q6_K, s110.F32

CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


def reject_plan(substr, data, **kw):
    try:
        plan_engine(data, **kw)
    except Qwen38Error as e:
        assert substr in str(e), f"{substr!r} not in error {e!r}"
        return str(e)
    raise AssertionError(f"silent plan, expected reject naming {substr!r}")


@case("H1 base fused MoE+PLE binds once, schedules LLLFLLLF")
def _():
    tensors = base_tensors()
    p = plan_engine(build(base_md(), tensors), ctx=1024)
    assert [b.name for b in p.bindings] != []  # non-empty
    assert sorted(b.name for b in p.bindings) == sorted(tensors)
    assert len({b.name for b in p.bindings}) == len(tensors)
    kernels = {b.kernel for b in p.bindings}
    assert kernels <= {"f32_param", "f32_matvec", "q4k_matvec",
                       "q6k_matvec", "q4k_expert_matvec",
                       "q6k_expert_matvec", "embedding_gather",
                       "logits_matvec", "ple_gather"}, kernels
    assert {"q4k_expert_matvec", "q6k_expert_matvec", "ple_gather",
            "embedding_gather"} <= kernels, kernels
    assert [l.kind for l in p.layers] == [
        "linear"] * 3 + ["full"] + ["linear"] * 3 + ["full"]
    assert [l.index for l in p.layers if "ple" in l.ops] == [0]
    assert [l.index for l in p.layers if "indexer" in l.ops] == [3, 7]
    assert [l.index for l in p.layers if "gdn" in l.ops] == [0, 1, 2, 4, 5, 6]
    assert all("moe" in l.ops for l in p.layers)
    assert p.dormant_weight_bytes == 0
    assert p.active_weight_bytes == p.total_weight_bytes > 0
    print(f"  bindings={len(p.bindings)} kernels={sorted(kernels)} "
          f"total_weight_bytes={p.total_weight_bytes} "
          f"manifest={p.manifest_sha256[:12]}")


@case("H2 separate+dense+noPLE+MTP dormant, untied logits")
def _():
    tensors = base_tensors(fused=False, moe=False, ple=False, mtp=1)
    tensors["output.weight"] = ((H, VOCAB), Q6_K)
    p = plan_engine(build(base_md(moe=False, ple=False, mtp=1), tensors),
                    ctx=1024)
    assert all("dense_ffn" in l.ops for l in p.layers)
    assert not any("ple" in l.ops or "moe" in l.ops for l in p.layers)
    assert len(p.layers) == 8  # MTP block never scheduled
    assert p.dormant_weight_bytes > 0
    assert p.active_weight_bytes == p.total_weight_bytes - p.dormant_weight_bytes
    by_name = {b.name: b for b in p.bindings}
    assert by_name["output.weight"].kernel == "logits_matvec"
    assert by_name["token_embd.weight"].kernel == "embedding_gather"
    assert all(b.layer < 8 or b.name.startswith("blk.8.")
               for b in p.bindings if b.layer >= 8)
    print(f"  dormant={p.dormant_weight_bytes} active={p.active_weight_bytes} "
          f"total={p.total_weight_bytes}")


@case("H3 manifest/schedule order-independent, repeatable, no mutation")
def _():
    tensors = base_tensors()
    data = build(base_md(), tensors)
    shuffled = dict(reversed(list(tensors.items())))
    p1 = plan_engine(data, ctx=1024)
    p2 = plan_engine(build(base_md(), shuffled), ctx=1024)
    assert p1.manifest_sha256 == p2.manifest_sha256
    assert p1.layers == p2.layers and p1.state_bytes == p2.state_bytes
    before = bytes(data)
    assert plan_engine(data, ctx=1024) == p1
    assert data == before


@case("H4 byte accounting exact, expert slices exact")
def _():
    tensors = base_tensors(mtp=1)
    expect = 0
    for dims, tid in tensors.values():
        be, bb = s110.BLOCK[tid]
        size = (dims[0] // be) * bb
        for d in dims[1:]:
            size *= d
        expect += size
    p = plan_engine(build(base_md(mtp=1), tensors), ctx=1024)
    assert p.total_weight_bytes == expect, (p.total_weight_bytes, expect)
    assert sum(b.byte_size for b in p.bindings) == expect
    global_bytes = sum(b.byte_size for b in p.bindings if b.layer == -1)
    assert (sum(l.weight_bytes for l in p.layers) + global_bytes
            + p.dormant_weight_bytes) == expect
    experts = [b for b in p.bindings if b.role.endswith("_exps")]
    assert experts and all(b.slice_bytes * p.config.n_expert == b.byte_size
                           for b in experts)
    print(f"  total={expect} global={global_bytes} "
          f"expert_tensors={len(experts)}")


@case("H5 state formulas exact at ctx=1024, kv f16 halves KV only")
def _():
    data = build(base_md(), base_tensors())
    pf = plan_engine(data, ctx=1024, kv="f32")
    ph = plan_engine(data, ctx=1024, kv="f16")
    full = [l for l in pf.layers if l.kind == "full"]
    linear = [l for l in pf.layers if l.kind == "linear"]
    assert all(l.kv_bytes == 1024 * 2 * 64 * 2 * 4 for l in full)  # 1048576
    assert all(l.indexer_bytes == (1024 // 4) * 64 * 4 for l in full)
    assert all(l.gdn_state_bytes == 4 * 64 ** 2 * 4 for l in linear)
    assert all(l.conv_state_bytes == 3 * 512 * 4 for l in linear)
    assert all(l.kv_bytes == 0 and l.indexer_bytes == 0 for l in linear)
    assert all(l.gdn_state_bytes == 0 and l.conv_state_bytes == 0
               for l in full)
    assert pf.hc_residual_bytes == 512 * 4
    assert sum(l.kv_bytes for l in ph.layers) * 2 == \
        sum(l.kv_bytes for l in pf.layers)
    assert pf.state_bytes - ph.state_bytes == \
        sum(l.kv_bytes for l in pf.layers) // 2
    print(f"  state_f32={pf.state_bytes} state_f16={ph.state_bytes} "
          f"kv_per_full={full[0].kv_bytes} indexer={full[0].indexer_bytes} "
          f"gdn={linear[0].gdn_state_bytes} conv={linear[0].conv_state_bytes}")


@case("H6 engine fences stricter than validator reject named")
def _():
    tensors = base_tensors()
    tensors["per_layer_token_embd.scale"] = ((1,), F32)
    data = build(base_md(), tensors)
    validate(data)  # s110 accepts; the fence below is this layer's
    reject_plan("per_layer_token_embd.scale", data, ctx=1024)
    md = base_md(); md["general.alignment"] = 16
    data = build(md, base_tensors())
    validate(data)
    reject_plan("alignment", data, ctx=1024)
    data = build(base_md(), base_tensors())
    reject_plan("ctx", data, ctx=0)
    reject_plan("context_length", data, ctx=4097)
    reject_plan("indexer_top_k", data, ctx=4)  # top_k=8


@case("H7 invalid arch propagates named; plan cost [VM t1]")
def _():
    md = base_md(); md["general.architecture"] = "qwen38"
    reject_plan("qwen38", build(md, base_tensors()), ctx=1024)
    data = build(base_md(), base_tensors())
    times = []
    for _ in range(21):
        t0 = time.perf_counter()
        plan_engine(data, ctx=1024)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    print(f"  plan median {med * 1000:.2f} ms over 21 [VM t1], "
          f"loadavg {os.getloadavg()}")
    assert med < 1.0, med


if __name__ == "__main__":
    for name, fn in CASES:
        fn()
        print(f"PASS {name}")
    print(f"s543 gate: {len(CASES)}/{len(CASES)} cases pass [VM t1]")
