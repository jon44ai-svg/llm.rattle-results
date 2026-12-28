#!/usr/bin/env python3
"""Independent Python oracle for Q5_K dequant + matvec (s437).

Format from local llama.cpp ggml-common.h block_q5_K (176 B / 256 elem):
  d f16 @0, dmin f16 @2, scales[12] @4 (6-bit scale/min, Q4_K packing),
  qh[32] @16 (high bit), qs[128] @48 (low nibbles).
Dequant: y = (d*sc_j)*u - (dmin*mn_j), u in 0..31, sub-block j = i//32,
qh bit for element i is bit (i//32) of qh[i%32].

Synthetic generation is shared verbatim with q5k.c (same LCG as
kernels/q4k-block/oracle.py): d f16 bits in [0x1000,0x1800),
dmin bits in [0x0C00,0x1400), remaining 172 bytes uniform random;
activations ((r % 20001) - 10000) / 10000 as f32.
No model download; synthetic blocks only.
"""
from __future__ import annotations

import struct
import sys

MASK64 = (1 << 64) - 1
BLOCK_BYTES = 176
QK_K = 256
TYPE_Q5_K = 13


class Lcg:
    def __init__(self, seed: int):
        self.seed = seed & MASK64

    def next_u64(self) -> int:
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & MASK64
        return self.seed ^ (self.seed >> 33)


def f16_to_f64(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def scale_min(packed: bytes, j: int) -> tuple[int, int]:
    """ggml get_scale_min_k4; packed = 12 scale bytes, j = sub-block 0..7."""
    assert len(packed) == 12 and 0 <= j < 8
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    scale = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4)
    mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4)
    return scale, mn


def u_at(block: bytes, i: int) -> int:
    assert len(block) == BLOCK_BYTES and 0 <= i < QK_K
    j, lane = divmod(i, 32)
    byte = block[48 + 32 * (j // 2) + lane]
    low = (byte & 0x0F) if j % 2 == 0 else (byte >> 4)
    high = (block[16 + lane] >> j) & 1
    return low | (high << 4)


def dequant_block_f64(block: bytes) -> list[float]:
    d = f16_to_f64(struct.unpack_from("<H", block, 0)[0])
    dmin = f16_to_f64(struct.unpack_from("<H", block, 2)[0])
    out = []
    for j in range(8):
        sc, mn = scale_min(block[4:16], j)
        d1, m1 = d * sc, dmin * mn
        out.extend(d1 * u_at(block, 32 * j + lane) - m1 for lane in range(32))
    return out


def block_sm(block: bytes, q: list[int]) -> tuple[int, int]:
    """Exact integers S, M for q8 activations q in [-127,127] (ggml shape)."""
    assert len(q) == QK_K and all(-127 <= x <= 127 for x in q)
    s = m = 0
    for j in range(8):
        sc, mn = scale_min(block[4:16], j)
        s += sc * sum(u_at(block, 32 * j + lane) * q[32 * j + lane] for lane in range(32))
        m += mn * sum(q[32 * j:32 * j + 32])
    return s, m


def gen_block(rng: Lcg) -> bytes:
    d_bits = 0x1000 + rng.next_u64() % 0x800
    dmin_bits = 0x0C00 + rng.next_u64() % 0x800
    rest = bytes(rng.next_u64() % 256 for _ in range(BLOCK_BYTES - 4))
    return struct.pack("<HH", d_bits, dmin_bits) + rest


def gen_activation(rng: Lcg) -> float:
    """f32-exact activation in [-1, 1], same formula as q5k.c."""
    v = (rng.next_u64() % 20001 - 10000) / 10000.0
    return struct.unpack("<f", struct.pack("<f", v))[0]


def matvec_f64(blocks: list[bytes], x: list[float], rows: int, cols: int) -> list[float]:
    per_row = cols // QK_K
    assert len(blocks) == rows * per_row and len(x) == cols
    y = []
    for r in range(rows):
        acc = 0.0
        for b in range(per_row):
            w = dequant_block_f64(blocks[r * per_row + b])
            acc += sum(wi * xi for wi, xi in zip(w, x[b * QK_K:(b + 1) * QK_K]))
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
        from gguf.quants import Q5_K
    except Exception as e:  # noqa: BLE001 - report, don't hide
        print(f"gguf-py unavailable: {e}")
        return None
    arr = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(len(blocks), BLOCK_BYTES)
    return Q5_K.dequantize_blocks(arr)


if __name__ == "__main__":
    rng = Lcg(0x5EED437)
    blocks = [gen_block(rng) for _ in range(64)]
    ref = gguf_py_dequant(blocks)
    if ref is not None:
        import numpy as np

        mine = np.array([dequant_block_f64(b) for b in blocks], dtype=np.float64)
        err = float(np.max(np.abs(mine - ref.astype(np.float64))))
        print(f"oracle f64 vs gguf-py f32: max abs err {err:.3e} over {mine.size} elem")
        assert err < 1e-6
    # S/M identity: dequant dot with q == d*S - dmin*M (exact in f64 here
    # up to rounding of the two products).
    q = [int(rng.next_u64() % 255) - 127 for _ in range(QK_K)]
    for b in blocks[:8]:
        s, m = block_sm(b, q)
        d = f16_to_f64(struct.unpack_from("<H", b, 0)[0])
        dmin = f16_to_f64(struct.unpack_from("<H", b, 2)[0])
        direct = sum(w * qi for w, qi in zip(dequant_block_f64(b), q))
        assert abs(direct - (d * s - dmin * m)) < 1e-9, (direct, d * s - dmin * m)
    print("oracle self-test OK")
