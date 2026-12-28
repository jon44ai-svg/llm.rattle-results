#!/usr/bin/env python3
"""s135 checks: byte-exact round-trip + oracle S/M/T equality, random+corner.

S/M/T are computed three ways and must agree exactly: from the orig block
(repack.q4_oracle_sm/q6_oracle_t), by parsing the repacked bytes directly
below (independent of the converter internals), and -- via the fixture
this file can emit -- by the s134 NEON kernel in test_kernel_feed.c.
"""
import random
import struct
import sys

from repack import (Q4_ORIG, Q4_REPACK, Q6_ORIG, Q6_REPACK, q4_oracle_sm,
                    q4_repack, q4_unrepack, q6_oracle_t, q6_repack,
                    q6_unrepack)

rng = random.Random(0x135)


def rand_q4():
    blk = bytearray(rng.randbytes(Q4_ORIG))
    struct.pack_into("<ee", blk, 0, rng.uniform(-2, 2), rng.uniform(-2, 2))
    return bytes(blk)


def rand_q6():
    blk = bytearray(rng.randbytes(Q6_ORIG))
    struct.pack_into("<e", blk, 208, rng.uniform(-2, 2))
    return bytes(blk)


def corner_q4(fill, d, dmin):
    blk = bytearray([fill] * Q4_ORIG)
    struct.pack_into("<ee", blk, 0, d, dmin)
    return bytes(blk)


def corner_q6(fill, d):
    blk = bytearray([fill] * Q6_ORIG)
    struct.pack_into("<e", blk, 208, d)
    return bytes(blk)


def repacked_q4_sm(data, row, padded, q):
    """S/M for one row parsed straight from R-interleaved repacked bytes."""
    s = m = 0
    for j in range(8):
        dsum = 0
        for k in range(16):
            byte = data[(j * 16 + k) * padded + row]
            dsum += (byte & 0x0F) * q[j * 32 + k]
            dsum += (byte >> 4) * q[j * 32 + 16 + k]
        scale = data[128 * padded + j * padded + row]
        mn = data[136 * padded + j * padded + row]
        s += scale * dsum
        m += mn * sum(q[j * 32:j * 32 + 32])
    return s, m


def repacked_q6_t(data, row, padded, q):
    t = 0
    for j in range(16):
        dsum = sum(struct.unpack_from(
            "<b", data, (j * 16 + k) * padded + row)[0] * q[j * 16 + k]
            for k in range(16))
        scale = struct.unpack_from(
            "<b", data, 256 * padded + j * padded + row)[0]
        t += scale * dsum
    return t


def check(rows4, rows6, r, q):
    n_rows, nblk = len(rows4), len(rows4[0])
    padded = n_rows + (-n_rows) % r
    data4, data6 = q4_repack(rows4, r), q6_repack(rows6, r)
    assert len(data4) == nblk * padded * Q4_REPACK, len(data4)
    assert len(data6) == nblk * padded * Q6_REPACK, len(data6)
    assert q4_unrepack(data4, n_rows, nblk, r) == rows4, "Q4 round-trip"
    assert q6_unrepack(data6, n_rows, nblk, r) == rows6, "Q6 round-trip"
    if nblk == 1:  # per-block oracle vs repacked-byte parse
        for row in range(n_rows):
            assert repacked_q4_sm(data4, row, padded, q) == \
                q4_oracle_sm(rows4[row][0], q), f"Q4 S/M row {row}"
            assert repacked_q6_t(data6, row, padded, q) == \
                q6_oracle_t(rows6[row][0], q), f"Q6 T row {row}"
        for row in range(n_rows, padded):  # pad rows dot to zero
            assert repacked_q4_sm(data4, row, padded, q) == (0, 0)
            assert repacked_q6_t(data6, row, padded, q) == 0
    return data4, data6


def main():
    cases = 0
    # Corner blocks: zero, all-max bits, alternating, f16 subnormal/-0 d,
    # u=8-equivalent fill (0x88 nibbles), Q6 u=0 (0x00) and u=63 (0xFF).
    sub = struct.unpack("<e", struct.pack("<H", 0x0001))[0]
    corners4 = [corner_q4(0x00, 0.0, -0.0), corner_q4(0xFF, 1.0, 2.0),
                corner_q4(0x88, sub, 65504.0), corner_q4(0xA5, -1.5, 0.25)]
    corners6 = [corner_q6(0x00, 0.0), corner_q6(0xFF, 1.0),
                corner_q6(0x80, sub), corner_q6(0x5A, -65504.0)]
    qs = [[127] * 256, [-127] * 256, [0] * 256,
          [127 if i % 2 else -127 for i in range(256)]]
    for q in qs:
        check([[b] for b in corners4], [[b] for b in corners6], 4, q)
        cases += 1
    # Random: every R, row counts incl. padding tails, multi-block rows.
    for r in (1, 2, 4):
        for n_rows in (1, 3, 4, 5, 7, 8):
            for nblk in (1, 3):
                q = [rng.randint(-127, 127) for _ in range(256)]
                rows4 = [[rand_q4() for _ in range(nblk)]
                         for _ in range(n_rows)]
                rows6 = [[rand_q6() for _ in range(nblk)]
                         for _ in range(n_rows)]
                check(rows4, rows6, r, q)
                cases += 1
    # Bulk single-block random round-trips.
    for _ in range(2000):
        q = [rng.randint(-127, 127) for _ in range(256)]
        check([[rand_q4()]], [[rand_q6()]], 4, q)
        cases += 1
    # Rejections: non-finite d, bad R, ragged rows, corrupt repacked field.
    bad = bytearray(rand_q4()); struct.pack_into("<e", bad, 0, float("inf"))
    for fn in (lambda: q4_repack([[bytes(bad)]]),
               lambda: q4_repack([[rand_q4()]], r=3),
               lambda: q6_repack([[rand_q6()], [rand_q6(), rand_q6()]])):
        try:
            fn(); raise AssertionError("should have raised")
        except ValueError:
            pass
    corrupt = bytearray(q6_repack([[rand_q6()]], r=1))
    corrupt[0] = 32  # centered value out of [-32,31]
    try:
        q6_unrepack(bytes(corrupt), 1, 1, r=1)
        raise AssertionError("should have raised")
    except ValueError:
        pass

    print(f"PASS: {cases} cases (round-trip exact, S/M/T oracle-equal, "
          f"Q4 {Q4_ORIG}->{Q4_REPACK} B, Q6 {Q6_ORIG}->{Q6_REPACK} B)")

    if len(sys.argv) > 2 and sys.argv[1] == "--fixture":
        # One R=4 group for test_kernel_feed.c: repacked bytes + q + S/M/T.
        q = [rng.randint(-127, 127) for _ in range(256)]
        rows4 = [[rand_q4()] for _ in range(4)]
        rows6 = [[rand_q6()] for _ in range(4)]
        data4, data6 = check(rows4, rows6, 4, q)
        with open(sys.argv[2], "wb") as f:
            f.write(data4 + data6)
            f.write(struct.pack("<256b", *q))
            for row in range(4):
                s, m = q4_oracle_sm(rows4[row][0], q)
                f.write(struct.pack("<3i", s, m,
                                    q6_oracle_t(rows6[row][0], q)))
        print(f"fixture written: {sys.argv[2]}")


if __name__ == "__main__":
    main()
