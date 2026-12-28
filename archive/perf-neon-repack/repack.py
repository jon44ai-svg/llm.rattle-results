#!/usr/bin/env python3
"""s135 ARM/NEON repack converter prototype (contract: perf-neon/DESIGN.md).

Layouts (little-endian, SoA; R = rows interleaved, R in {1,2,4}, default 4
so one NEON ld4 deinterleaves a 16-byte chunk into one vector per row):

  Q4_K orig 144 B -> 152 B/block:
    qs     [blk][j=8][k=16][row]  u8, low nibble u[j*32+k],
                                   high nibble u[j*32+16+k] (subblock-major:
                                   one load feeds two SDOTs, no shuffle)
    scales [blk][j][row]          u8, pre-extracted 6-bit scale (0..63)
    mins   [blk][j][row]          u8, pre-extracted 6-bit min   (0..63)
    d      [blk][row]             f32 (exact f16->f32)
    dmin   [blk][row]             f32
  Q6_K orig 210 B -> 276 B/block:
    c      [blk][j=16][k=16][row] i8, centered c = u-32 in [-32,31]
                                   (zero unpack before SDOT)
    scales [blk][j][row]          i8
    d      [blk][row]             f32

Input/output shape: rows = list of rows, each row = list of orig blocks
(bytes, 144 or 210). Row count is padded up to a multiple of R with
canonical zero blocks (dot = 0); pass n_rows to the inverse to drop pads.
All conversions are exact: inverse(repack(x)) == x byte-for-byte, and the
integer dot terms S/M (Q4) / T (Q6) are unchanged. Non-finite d/dmin and
out-of-range repacked fields are rejected rather than silently rounded.
"""
from __future__ import annotations

import math
import struct

Q4_ORIG, Q4_REPACK = 144, 152
Q6_ORIG, Q6_REPACK = 210, 276
VALID_R = (1, 2, 4)


def _f16_to_f32_bits(blk: bytes, at: int) -> bytes:
    v = struct.unpack_from("<e", blk, at)[0]
    if not math.isfinite(v):
        raise ValueError("non-finite d/dmin not supported")
    return struct.pack("<f", v)


def _f32_to_f16_bits(data: bytes, at: int) -> bytes:
    v = struct.unpack_from("<f", data, at)[0]
    if not math.isfinite(v):
        raise ValueError("non-finite d/dmin not supported")
    out = struct.pack("<e", v)
    if struct.pack("<f", struct.unpack("<e", out)[0]) != data[at:at + 4]:
        raise ValueError("d/dmin not exactly f16-representable")
    return out


def _check(rows, blk_len, r):
    if r not in VALID_R:
        raise ValueError(f"R must be one of {VALID_R}")
    if not rows or not rows[0]:
        raise ValueError("need >=1 row and >=1 block per row")
    nblk = len(rows[0])
    for row in rows:
        if len(row) != nblk:
            raise ValueError("ragged rows")
        for blk in row:
            if len(blk) != blk_len:
                raise ValueError(f"block must be {blk_len} B")
    return nblk


def _pad(rows, blk_len, r):
    pad = (-len(rows)) % r
    return rows + [[bytes(blk_len)] * len(rows[0])] * pad


# ---- Q4_K field extraction / reconstruction (ggml packing) ----

def q4_fields(blk: bytes):
    """-> (u[256], scales[8], mins[8]) from an orig 144 B block."""
    packed, qs = blk[4:16], blk[16:144]
    scales, mins = [], []
    for j in range(8):
        if j < 4:
            scales.append(packed[j] & 63)
            mins.append(packed[j + 4] & 63)
        else:
            scales.append((packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4))
            mins.append((packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))
    u = [0] * 256
    for i in range(256):
        byte = qs[32 * (i // 64) + (i % 32)]
        u[i] = (byte & 0x0F) if i % 64 < 32 else (byte >> 4)
    return u, scales, mins


def _q4_orig(u, scales, mins, d_bits, dmin_bits) -> bytes:
    if any(not 0 <= s <= 63 for s in scales + mins):
        raise ValueError("Q4 scale/min out of 6-bit range")
    packed = bytearray(12)
    for j in range(4):
        packed[j] = scales[j] | ((scales[j + 4] >> 4) << 6)
        packed[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6)
        packed[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4)
    qs = bytearray(128)
    for i in range(256):
        at = 32 * (i // 64) + (i % 32)
        if i % 64 < 32:
            qs[at] |= u[i]
        else:
            qs[at] |= u[i] << 4
    return d_bits + dmin_bits + bytes(packed) + bytes(qs)


def q4_repack(rows, r=4) -> bytes:
    nblk = _check(rows, Q4_ORIG, r)
    rows = _pad(rows, Q4_ORIG, r)
    out = bytearray()
    for b in range(nblk):
        fields = [q4_fields(row[b]) for row in rows]
        for j in range(8):
            for k in range(16):
                for u, _, _ in fields:
                    out.append(u[j * 32 + k] | (u[j * 32 + 16 + k] << 4))
        for j in range(8):
            out += bytes(f[1][j] for f in fields)
        for j in range(8):
            out += bytes(f[2][j] for f in fields)
        for row in rows:
            out += _f16_to_f32_bits(row[b], 0)
        for row in rows:
            out += _f16_to_f32_bits(row[b], 2)
    assert len(out) == nblk * len(rows) * Q4_REPACK
    return bytes(out)


def q4_unrepack(data: bytes, n_rows: int, nblk: int, r=4):
    if r not in VALID_R or n_rows < 1 or nblk < 1:
        raise ValueError("bad shape")
    padded = n_rows + (-n_rows) % r
    if len(data) != nblk * padded * Q4_REPACK:
        raise ValueError("size mismatch")
    rows = [[None] * nblk for _ in range(padded)]
    at = 0
    for b in range(nblk):
        u = [[0] * 256 for _ in range(padded)]
        for j in range(8):
            for k in range(16):
                for row in range(padded):
                    byte = data[at]; at += 1
                    u[row][j * 32 + k] = byte & 0x0F
                    u[row][j * 32 + 16 + k] = byte >> 4
        scales = [[0] * 8 for _ in range(padded)]
        mins = [[0] * 8 for _ in range(padded)]
        for j in range(8):
            for row in range(padded):
                scales[row][j] = data[at]; at += 1
        for j in range(8):
            for row in range(padded):
                mins[row][j] = data[at]; at += 1
        d = [_f32_to_f16_bits(data, at + 4 * row) for row in range(padded)]
        at += 4 * padded
        dmin = [_f32_to_f16_bits(data, at + 4 * row) for row in range(padded)]
        at += 4 * padded
        for row in range(padded):
            rows[row][b] = _q4_orig(u[row], scales[row], mins[row],
                                     d[row], dmin[row])
    return rows[:n_rows]


# ---- Q6_K field extraction / reconstruction (ggml packing) ----

def q6_fields(blk: bytes):
    """-> (u[256] in 0..63, scales[16] i8) from an orig 210 B block."""
    u = [0] * 256
    for i in range(256):
        half, lane, quad = i // 128, i % 32, (i % 128) // 32
        ql0, ql1 = blk[64 * half + lane], blk[64 * half + 32 + lane]
        qh = blk[128 + 32 * half + lane]
        low = (ql0 & 0x0F, ql1 & 0x0F, ql0 >> 4, ql1 >> 4)[quad]
        u[i] = low | (((qh >> (2 * quad)) & 3) << 4)
    return u, list(struct.unpack_from("<16b", blk, 192))


def _q6_orig(u, scales, d_bits) -> bytes:
    blk = bytearray(210)
    for i in range(256):
        half, lane, quad = i // 128, i % 32, (i % 128) // 32
        if quad == 0:
            blk[64 * half + lane] |= u[i] & 0x0F
        elif quad == 1:
            blk[64 * half + 32 + lane] |= u[i] & 0x0F
        elif quad == 2:
            blk[64 * half + lane] |= (u[i] & 0x0F) << 4
        else:
            blk[64 * half + 32 + lane] |= (u[i] & 0x0F) << 4
        blk[128 + 32 * half + lane] |= ((u[i] >> 4) & 3) << (2 * quad)
    struct.pack_into("<16b", blk, 192, *scales)
    blk[208:210] = d_bits
    return bytes(blk)


def q6_repack(rows, r=4) -> bytes:
    nblk = _check(rows, Q6_ORIG, r)
    rows = _pad(rows, Q6_ORIG, r)
    out = bytearray()
    for b in range(nblk):
        fields = [q6_fields(row[b]) for row in rows]
        for j in range(16):
            for k in range(16):
                for u, _ in fields:
                    out.append((u[j * 16 + k] - 32) & 0xFF)
        for j in range(16):
            out += struct.pack(f"<{len(rows)}b",
                               *(f[1][j] for f in fields))
        for row in rows:
            out += _f16_to_f32_bits(row[b], 208)
    assert len(out) == nblk * len(rows) * Q6_REPACK
    return bytes(out)


def q6_unrepack(data: bytes, n_rows: int, nblk: int, r=4):
    if r not in VALID_R or n_rows < 1 or nblk < 1:
        raise ValueError("bad shape")
    padded = n_rows + (-n_rows) % r
    if len(data) != nblk * padded * Q6_REPACK:
        raise ValueError("size mismatch")
    rows = [[None] * nblk for _ in range(padded)]
    at = 0
    for b in range(nblk):
        u = [[0] * 256 for _ in range(padded)]
        for j in range(16):
            for k in range(16):
                for row in range(padded):
                    c = struct.unpack_from("<b", data, at)[0]; at += 1
                    if not -32 <= c <= 31:
                        raise ValueError("Q6 centered value out of range")
                    u[row][j * 16 + k] = c + 32
        scales = [[0] * 16 for _ in range(padded)]
        for j in range(16):
            for row in range(padded):
                scales[row][j] = struct.unpack_from("<b", data, at)[0]
                at += 1
        d = [_f32_to_f16_bits(data, at + 4 * row) for row in range(padded)]
        at += 4 * padded
        for row in range(padded):
            rows[row][b] = _q6_orig(u[row], scales[row], d[row])
    return rows[:n_rows]


# ---- integer oracle dots (same S/M/T the NEON kernel returns) ----

def q4_oracle_sm(blk: bytes, q) -> tuple[int, int]:
    u, scales, mins = q4_fields(blk)
    s = m = 0
    for j in range(8):
        s += scales[j] * sum(u[j * 32 + k] * q[j * 32 + k] for k in range(32))
        m += mins[j] * sum(q[j * 32:j * 32 + 32])
    return s, m


def q6_oracle_t(blk: bytes, q) -> int:
    u, scales = q6_fields(blk)
    return sum(scales[j] * sum((u[j * 16 + k] - 32) * q[j * 16 + k]
                                for k in range(16)) for j in range(16))
