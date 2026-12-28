#!/usr/bin/env python3
"""Independent Python oracle for Q8_0 dequant + matvec (s438).

Format from local llama.cpp ggml-common.h block_q8_0 (34 B / 32 elem):
  d f16 @0, qs[32] int8 @2. Dequant: y_i = d * qs_i
(gguf-py Q8_0.dequantize_blocks: x.astype(f32) * d).

Synthetic generation is shared verbatim with q8.c (same LCG family as
kernels-q5k/oracle.py): d f16 bits in [0x1000,0x1800) (d in
~[0.00049, 0.00195]), remaining 32 bytes uniform random (full int8
range incl. -128); activations ((r % 20001) - 10000) / 10000 as f32.
No model download; synthetic blocks only.
"""
from __future__ import annotations

import struct
import sys

MASK64 = (1 << 64) - 1
BLOCK_BYTES = 34
QK = 32
TYPE_Q8_0 = 8


class Lcg:
    def __init__(self, seed: int):
        self.seed = seed & MASK64

    def next_u64(self) -> int:
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & MASK64
        return self.seed ^ (self.seed >> 33)


def f16_to_f64(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def qs_at(block: bytes, i: int) -> int:
    assert len(block) == BLOCK_BYTES and 0 <= i < QK
    v = block[2 + i]
    return v - 256 if v >= 128 else v


def dequant_block_f64(block: bytes) -> list[float]:
    d = f16_to_f64(struct.unpack_from("<H", block, 0)[0])
    return [d * qs_at(block, i) for i in range(QK)]


def block_s(block: bytes, q: list[int]) -> int:
    """Exact integer S = sum qs_i * q_i for q8 activations q in [-127,127]."""
    assert len(q) == QK and all(-127 <= x <= 127 for x in q)
    return sum(qs_at(block, i) * q[i] for i in range(QK))


def gen_block(rng: Lcg) -> bytes:
    d_bits = 0x1000 + rng.next_u64() % 0x800
    rest = bytes(rng.next_u64() % 256 for _ in range(BLOCK_BYTES - 2))
    return struct.pack("<H", d_bits) + rest


def gen_activation(rng: Lcg) -> float:
    """f32-exact activation in [-1, 1], same formula as q8.c."""
    v = (rng.next_u64() % 20001 - 10000) / 10000.0
    return struct.unpack("<f", struct.pack("<f", v))[0]


def matvec_f64(blocks: list[bytes], x: list[float], rows: int, cols: int) -> list[float]:
    per_row = cols // QK
    assert len(blocks) == rows * per_row and len(x) == cols
    y = []
    for r in range(rows):
        acc = 0.0
        for b in range(per_row):
            w = dequant_block_f64(blocks[r * per_row + b])
            acc += sum(wi * xi for wi, xi in zip(w, x[b * QK:(b + 1) * QK]))
        y.append(acc)
    return y


def gguf_py_dequant(blocks: list[bytes]):
    """Dequant via gguf-py from the local llama.cpp checkout, or None."""
    import os

    for cand in (os.path.expanduser("~/workspace/llama.cpp/gguf-py"),):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    try:
        import numpy as np
        from gguf.quants import Q8_0
    except Exception as e:  # noqa: BLE001 - report, don't hide
        print(f"gguf-py unavailable: {e}")
        return None
    arr = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(len(blocks), BLOCK_BYTES)
    return Q8_0.dequantize_blocks(arr)


if __name__ == "__main__":
    rng = Lcg(0x5EED438)
    blocks = [gen_block(rng) for _ in range(64)]
    ref = gguf_py_dequant(blocks)
    if ref is not None:
        import numpy as np

        mine = np.array([dequant_block_f64(b) for b in blocks], dtype=np.float64)
        err = float(np.max(np.abs(mine - ref.astype(np.float64))))
        print(f"oracle f64 vs gguf-py f32: max abs err {err:.3e} over {mine.size} elem")
        assert err < 1e-9
    # S identity: dequant dot with q == d*S (exact integers, f64 rounding only).
    q = [int(rng.next_u64() % 255) - 127 for _ in range(QK)]
    for b in blocks[:8]:
        s = block_s(b, q)
        d = f16_to_f64(struct.unpack_from("<H", b, 0)[0])
        direct = sum(w * qi for w, qi in zip(dequant_block_f64(b), q))
        assert abs(direct - d * s) < 1e-12, (direct, d * s)
    # Crafted corners: qs=-128 (sign-trick edge), qs=127, alternating.
    for qs_val, q_val, expect in ((-128, 127, -520192), (127, -127, -516128),
                                  (-128, -127, 520192)):
        blk = struct.pack("<H", 0x1400) + bytes([qs_val & 0xFF] * QK)
        assert block_s(blk, [q_val] * QK) == expect
    print("oracle self-test OK")
