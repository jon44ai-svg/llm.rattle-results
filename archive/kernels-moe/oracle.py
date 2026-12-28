#!/usr/bin/env python3
"""Synthetic case generator + f64 oracle for s113 MoE probe.

No model download: every expert weight is a deterministic synthetic
quant block with controlled scale fields so activations/outputs are
O(1). Case: E=8, k=3, hidden=256, inter=256, expert types cycling
Q4_K/Q5_K/Q6_K/Q8_0 (each expert single-type; mixed-type is tested
separately in the C probe), shared expert Q6_K.

case.bin layout (little-endian), read by bench_moe.c:
  header 5 x i32: E, k, hidden, inter, has_shared
  logits f32[E], shared_logit f32, x f32[hidden]
  for each expert, then shared: gate, up, down tensors, each
    type_id i32, packed block bytes (rows*cols/elems*bytes)
deq_<type>.bin: 2048 synthetic blocks of that type for the
bit-identical-vs-gguf-py gate.
"""
from __future__ import annotations

import math
import os
import random
import struct
import sys

TYPES = {8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}
NAMES = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
E, K, HIDDEN, INTER = 8, 3, 256, 256
EXPERT_TYPES = [12, 13, 14, 8, 13, 14, 8, 12]
SHARED_TYPE = 14
SEED = 113113


def f16_bytes(v: float) -> bytes:
    return struct.pack("<e", v)


def make_block(rng: random.Random, type_id: int) -> bytes:
    """Random packed block with scale fields pinned small."""
    elems, nbytes = TYPES[type_id]
    blk = bytearray(rng.getrandbits(8) for _ in range(nbytes))
    if type_id == 8:  # d, qs int8: |w| <= 0.0015*127 ~ 0.19
        blk[0:2] = f16_bytes(0.0015)
    elif type_id == 12:  # (d*sc)*u-(dmin*mn), sc/mn<=63, u<=15
        blk[0:2] = f16_bytes(0.0005)
        blk[2:4] = f16_bytes(0.0005)
    elif type_id == 13:  # u<=31
        blk[0:2] = f16_bytes(0.00025)
        blk[2:4] = f16_bytes(0.00025)
    elif type_id == 14:  # (d*sc)*(u-32), sc in [-3,3]
        for j in range(16):
            blk[192 + j] = rng.randint(-3, 3) & 0xFF
        blk[208:210] = f16_bytes(0.002)
    return bytes(blk)


def make_tensor(rng: random.Random, type_id: int, rows: int, cols: int) -> bytes:
    elems, _ = TYPES[type_id]
    assert cols % elems == 0
    return b"".join(make_block(rng, type_id)
                    for _ in range(rows * cols // elems))


def generate_case() -> dict:
    rng = random.Random(SEED)
    logits = [rng.uniform(-2.0, 2.0) for _ in range(E)]
    shared_logit = rng.uniform(-1.0, 1.0)
    x = [rng.uniform(-1.0, 1.0) for _ in range(HIDDEN)]

    def expert(type_id: int) -> dict:
        return {
            "type": type_id,
            "gate": make_tensor(rng, type_id, INTER, HIDDEN),
            "up": make_tensor(rng, type_id, INTER, HIDDEN),
            "down": make_tensor(rng, type_id, HIDDEN, INTER),
        }

    experts = [expert(t) for t in EXPERT_TYPES]
    shared = expert(SHARED_TYPE)
    return {"logits": logits, "shared_logit": shared_logit, "x": x,
            "experts": experts, "shared": shared}


def write_case(case: dict, path: str = "case.bin") -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", E, K, HIDDEN, INTER, 1))
        f.write(struct.pack(f"<{E}f", *case["logits"]))
        f.write(struct.pack("<f", case["shared_logit"]))
        f.write(struct.pack(f"<{HIDDEN}f", *case["x"]))
        for e in case["experts"] + [case["shared"]]:
            for name in ("gate", "up", "down"):
                f.write(struct.pack("<i", e["type"]))
                f.write(e[name])


def write_dequant_blocks(n_blocks: int = 2048) -> None:
    rng = random.Random(SEED + 1)
    for type_id in TYPES:
        with open(f"deq_{type_id}.bin", "wb") as f:
            for _ in range(n_blocks):
                f.write(make_block(rng, type_id))


# ---- f64 oracle (independent of the C code paths) ----

def gguf_py_dequant(type_id: int, raw: bytes):
    """gguf-py dequantized f32 array, or None if unavailable."""
    try:
        import numpy as np
        gguf_py = os.path.expanduser("~/workspace/llama.cpp/gguf-py")
        if gguf_py not in sys.path:
            sys.path.insert(0, gguf_py)
        from gguf import GGMLQuantizationType as T
        from gguf.quants import dequantize
    except Exception:
        return None
    qtype = {8: T.Q8_0, 12: T.Q4_K, 13: T.Q5_K, 14: T.Q6_K}[type_id]
    return dequantize(np.frombuffer(raw, np.uint8), qtype)


def route_f64(logits: list[float], k: int) -> tuple[list[int], list[float]]:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    total = sum(exps)
    probs = [v / total for v in exps]
    order = sorted(range(len(logits)), key=lambda i: (-probs[i], i))[:k]
    wsum = sum(probs[i] for i in order)
    return order, [probs[i] / wsum for i in order]


def sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


def matvec_f64(type_id: int, raw: bytes, rows: int, cols: int,
               x: list[float]) -> list[float]:
    w = gguf_py_dequant(type_id, raw)
    assert w is not None, "gguf-py required for f64 oracle"
    w = w.reshape(rows, cols).astype("float64")
    import numpy as np
    return (w @ np.asarray(x, dtype="float64")).tolist()


def expert_f64(e: dict, x: list[float]) -> list[float]:
    gate = matvec_f64(e["type"], e["gate"], INTER, HIDDEN, x)
    up = matvec_f64(e["type"], e["up"], INTER, HIDDEN, x)
    act = [(g * sigmoid(g)) * u for g, u in zip(gate, up)]
    return matvec_f64(e["type"], e["down"], HIDDEN, INTER, act)


def forward_f64(case: dict) -> tuple[list[int], list[float], float, list[float]]:
    ids, weights = route_f64(case["logits"], K)
    y = [0.0] * HIDDEN
    for eid, w in sorted(zip(ids, weights)):
        out = expert_f64(case["experts"][eid], case["x"])
        for i in range(HIDDEN):
            y[i] += w * out[i]
    g = sigmoid(case["shared_logit"])
    out = expert_f64(case["shared"], case["x"])
    for i in range(HIDDEN):
        y[i] += g * out[i]
    return ids, weights, g, y


if __name__ == "__main__":
    case = generate_case()
    write_case(case)
    write_dequant_blocks()
    ids, weights, g, y = forward_f64(case)
    print(f"case E={E} k={K} hidden={HIDDEN} inter={INTER} "
          f"types={EXPERT_TYPES} shared={SHARED_TYPE}")
    print(f"oracle ids={ids} weights={[round(w, 6) for w in weights]} "
          f"shared_gate={g:.6f}")
    print(f"oracle y[0:4]={[round(v, 6) for v in y[:4]]} "
          f"max|y|={max(abs(v) for v in y):.4f}")
