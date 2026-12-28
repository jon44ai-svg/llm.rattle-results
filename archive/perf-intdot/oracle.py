#!/usr/bin/env python3
"""Oracle for perf-intdot (2026-12-26).

Independent Python implementation of:
  * ggml quantize_row_q8_K_ref (llama.cpp ggml/src/ggml-quants.c),
    with every float op rounded to f32 and ggml's magic-number
    nearest_int replicated at the bit level. Deviation shared with
    the Rattle code: bsums zeroed on an all-zero block (ggml leaves
    them unwritten).
  * Q4_K integer dot: dot += d_q8*(d*S - dmin*M), S/M exact ints,
    M from bsums; Q6_K: dot += (d_q8*d)*T, T exact int (bsums form).
    Epilogue ops f32-rounded in the Rattle kernel's order, so Rattle
    int_scalar/int_simd must match int_bits exactly.
  * Scalar dequant f64 + f32seq (op-for-op mirror of dequant-real,
    which validated this dequant bit-exact on the same rows).

Quantizer test vectors regenerate the patterns in perf_intdot.rt
from their formulae, not from Rattle output.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "workspace/llm.rattle/loader/gguf"))
from gguf_ref import parse_file  # noqa: E402

GGUF = Path.home() / "workspace/models/Qwen3-0.6B-Q4_K_M.gguf"
MASK64 = (1 << 64) - 1


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f16(b: bytes, at: int) -> float:
    return struct.unpack_from("<e", b, at)[0]


def x_at(i: int) -> float:
    return (((i * 37 + 11) % 17) - 8) * 0.125


# ---- ggml quantize_row_q8_K_ref, exact ----

def nearest_int(fval: float) -> int:
    # ggml: float val = fval + 12582912.f; memcpy bits;
    # return (i & 0x007fffff) - 0x00400000. fval is f32.
    val = f32(fval + 12582912.0)
    return (f32_bits(val) & 0x007FFFFF) - 0x00400000


def quantize_block(x: list[float]) -> tuple[float, list[int], list[int]]:
    assert len(x) == 256
    max_v, amax = 0.0, 0.0
    for v in x:
        ax = abs(v)
        if ax > amax:
            amax, max_v = ax, v
    if amax == 0.0:
        return 0.0, [0] * 256, [0] * 16  # ggml: bsums unwritten
    iscale = f32(-127.0 / max_v)
    qs = [min(127, nearest_int(f32(iscale * v))) for v in x]
    bsums = [sum(qs[j * 16:(j + 1) * 16]) for j in range(16)]
    return f32(1.0 / iscale), qs, bsums


def quantize_row(x: list[float]):
    return [quantize_block(x[b * 256:(b + 1) * 256])
            for b in range(len(x) // 256)]


# ---- test-vector patterns (mirror perf_intdot.rt formulae) ----

def next_u64(seed: int) -> tuple[int, int]:
    seed = (seed * 6364136223846793005 + 1442695040888963407) & MASK64
    return seed, seed ^ (seed >> 33)


def qvec_patterns() -> dict[str, list[float]]:
    pats: dict[str, list[float]] = {}
    pats["main"] = [x_at(i) for i in range(256)]
    pats["zero"] = [0.0] * 256
    base = [((i % 7) - 3) * 0.03125 for i in range(256)]
    x = list(base); x[10] = 2.0; x[20] = -2.0; pats["tie_pos"] = x
    x = list(base); x[10] = -2.0; x[20] = 2.0; pats["tie_neg"] = x
    x = [0.0] * 256; x[100] = -0.5; pats["spike"] = x
    x = [0.0] * 256; x[0] = 127.0
    for i in range(1, 256):
        x[i] = -((i % 9) + 0.5) if i % 2 == 0 else (i % 5) + 0.5
    pats["halves"] = x
    seed = 0x123456789ABCDEF0
    x = []
    for _ in range(256):
        seed, w = next_u64(seed)
        x.append(((w % 4096) - 2048) * 0.001953125)
    pats["lcg"] = x
    return pats


# ---- weight blocks: dequant + integer dots ----

def q4k_scale_min(packed: bytes, j: int) -> tuple[int, int]:
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    scale = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4)
    mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4)
    return scale, mn


def q4k_u(blk: bytes, i: int) -> int:
    byte = blk[16 + 32 * (i // 64) + (i % 32)]
    return (byte & 0x0F) if i % 64 < 32 else (byte >> 4)


def q6k_u(blk: bytes, i: int) -> int:
    half, lane, quad = i // 128, i % 32, (i % 128) // 32
    ql0 = blk[64 * half + lane]
    ql1 = blk[64 * half + 32 + lane]
    qh = blk[128 + 32 * half + lane]
    low = (ql0 & 0x0F, ql1 & 0x0F, ql0 >> 4, ql1 >> 4)[quad]
    return low | (((qh >> (2 * quad)) & 3) << 4)


def dequant_block(blk: bytes, type_id: int) -> list[float]:
    if type_id == 12:
        d, dmin = f16(blk, 0), f16(blk, 2)
        sm = [q4k_scale_min(blk[4:16], j) for j in range(8)]
        return [d * sm[i // 32][0] * q4k_u(blk, i) - dmin * sm[i // 32][1]
                for i in range(256)]
    d = f16(blk, 208)
    scales = struct.unpack_from("<16b", blk, 192)
    return [d * scales[i // 16] * (q6k_u(blk, i) - 32) for i in range(256)]


def int_block_dot(blk: bytes, type_id: int, act) -> float:
    """One block's f32 epilogue contribution, Rattle op order."""
    d_q8, qs, bsums = act
    if type_id == 12:
        s_int = m_int = 0
        for j in range(8):
            scale, mn = q4k_scale_min(blk[4:16], j)
            dot = sum(q4k_u(blk, 32 * j + lane) * qs[32 * j + lane]
                      for lane in range(32))
            s_int += scale * dot
            m_int += mn * (bsums[2 * j] + bsums[2 * j + 1])
        d, dmin = f32(f16(blk, 0)), f32(f16(blk, 2))
        return f32(d_q8 * f32(f32(d * s_int) - f32(dmin * m_int)))
    scales = struct.unpack_from("<16b", blk, 192)
    t_int = 0
    for j in range(16):
        dot = sum(q6k_u(blk, 16 * j + lane) * qs[16 * j + lane]
                  for lane in range(16))
        t_int += scales[j] * (dot - 32 * bsums[j])
    d = f32(f16(blk, 208))
    return f32(f32(d_q8 * d) * t_int)


def row_results(data: bytes, type_id: int, row: int, cols: int):
    block_bytes = 144 if type_id == 12 else 210
    blocks = cols // 256
    x = [x_at(i) for i in range(cols)]
    acts = quantize_row(x)
    deq_f64 = 0.0
    int_f32 = 0.0
    for b in range(blocks):
        blk = data[(row * blocks + b) * block_bytes:
                   (row * blocks + b + 1) * block_bytes]
        w = dequant_block(blk, type_id)
        deq_f64 += sum(wi * x[b * 256 + i] for i, wi in enumerate(w))
        int_f32 = f32(int_f32 + int_block_dot(blk, type_id, acts[b]))
    return deq_f64, int_f32


def main() -> None:
    for name, x in qvec_patterns().items():
        d, qs, bsums = quantize_block([f32(v) for v in x])
        print(f"qvec {name} d_bits={f32_bits(d):08x} "
              f"qs={','.join(map(str, qs))} "
              f"bsums={','.join(map(str, bsums))}")

    x = [x_at(i) for i in range(1024)]
    for b, (d, qs, bsums) in enumerate(quantize_row(x)):
        print(f"q8k_main block={b} d_bits={f32_bits(d):08x} "
              f"qs_sum={sum(qs)} qs_sumsq={sum(q * q for q in qs)} "
              f"bsums={','.join(map(str, bsums))}")

    g = parse_file(str(GGUF))
    jobs = [("blk.0.attn_q.weight", [0, 1, 2, 3]),
            ("blk.0.attn_v.weight", [0, 1, 2, 3]),
            ("token_embd.weight", [151645, 9707])]
    for name, rows in jobs:
        t = g.by_name(name)
        data = g.tensor_bytes(t)
        print(f"tensor {name} type={t.type_id} dims={t.dims[0]},{t.dims[1]} "
              f"abs_offset={t.abs_offset} bytes={t.byte_size}")
        for r in rows:
            deq, intv = row_results(data, t.type_id, r, t.dims[0])
            print(f"row {name} {r} dequant_f64={deq:.9e} "
                  f"int={intv:.9e} int_bits={f32_bits(intv):08x} "
                  f"diff={intv - deq:.9e} "
                  f"rel_diff={(intv - deq) / deq if deq else 0.0:.9e}")


if __name__ == "__main__":
    main()
