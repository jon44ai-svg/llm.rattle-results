#!/usr/bin/env python3
"""s181 bound proof: engine-v17 q4k_block_sm_simd i16 wrap is
REACHABLE; the v18 split-16 reduce is exact.

Ranges, from engine-v17/engine.rt:
- u (nibble): low = byte & 0x0f, high = byte >> 4  -> [0, 15].
  Raw GGUF weight bits, no constraint.
- q (Q8_K qs): quantize_block picks signed max by amax (first
  wins ties), iscale = -127/max, q = clamp_high(nearest_int(
  iscale*x)). |x/max| <= 1 so iscale*x in [-127, 127] and
  q in [-127, 127] for finite x. No lower clamp is needed and
  none exists; q=-128 is unreachable, q=+127 is reachable
  (x = -max), q=-127 is reachable (x = max).
- Subblock: 32 consecutive (u, q) pairs, one scale.

Old: sum32 in i16. |sum| <= 32*15*127 = 60960 > 32767: wraps.
New: two 16-lane i16 halves. |half| <= 16*15*127 = 30480
< 32767 (and > -32768): exact, widened to i32 before adding.

Reachability is constructive below, through a faithful port of
quantize_block: x[0]=+1 sets max, x[32..64]=-1 (tie in amax,
max unchanged) gives q=+127 on the whole subblock j=1; packed
bytes 0xf0 give high nibble 15 there. Exact sum 60960, old i16
reduce -4576. Mirror gives -60960 -> +4576.
"""
import random
import struct


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def nearest_int(fval):
    # ggml magic round-to-nearest-even, as in engine.rt (f32 ops).
    val = f32(fval + 12582912.0)
    return (struct.unpack("I", struct.pack("f", val))[0] & 0x007FFFFF) - 0x00400000


def quantize_block(x):
    """Faithful port of engine-v17 quantize_block (qs only)."""
    assert len(x) == 256
    mx, amax = 0.0, 0.0
    for v in x:
        if abs(v) > amax:
            amax, mx = abs(v), v
    if amax == 0.0:
        return [0] * 256
    iscale = f32(-127.0 / mx)
    qs = []
    for v in x:
        q = nearest_int(f32(iscale * v))
        qs.append(127 if q > 127 else q)
    return qs


def wrap_i16(v):
    return ((v + 32768) % 65536) - 32768


def old_sum(u, q):
    return wrap_i16(sum(a * b for a, b in zip(u, q)))


def new_sum(u, q):
    return (wrap_i16(sum(a * b for a, b in zip(u[:16], q[:16])))
            + wrap_i16(sum(a * b for a, b in zip(u[16:], q[16:]))))


def main():
    # Arithmetic bounds.
    assert 32 * 15 * 127 == 60960 > 32767
    assert 16 * 15 * 127 == 30480 < 32767
    # Per-product fits i16 either way; only the 32-sum wraps.
    assert 15 * 127 == 1905

    # Constructive reachability through the real quantizer.
    for sign, want_q, want_exact, want_wrapped in (
            (+1.0, 127, 60960, -4576), (-1.0, -127, -60960, 4576)):
        # q=+127: subblock x = -max, max set outside subblock.
        # q=-127: subblock x = max itself (x = max -> q = -127).
        x = [0.0] * 256
        if want_q > 0:
            x[0] = sign      # sets signed max (first amax wins)
        for i in range(32, 64):
            x[i] = -sign if want_q > 0 else 1.0
        qs = quantize_block(x)
        assert qs[32:64] == [want_q] * 32
        u = [15] * 32        # packed bytes 0xf0, high nibble, j=1
        assert sum(a * b for a, b in zip(u, qs[32:64])) == want_exact
        assert old_sum(u, qs[32:64]) == want_wrapped  # v17 bug
        assert new_sum(u, qs[32:64]) == want_exact    # v18 fix
        print(f"edge sign={sign:+.0f}: q={want_q} exact={want_exact} "
              f"old_i16={want_wrapped} new_split16={want_exact}")

    # q range: quantizer never emits outside [-127, 127]
    # (random finite blocks incl. ties/extremes).
    rng = random.Random(181)
    for _ in range(20000):
        style = rng.randrange(3)
        if style == 0:
            x = [rng.uniform(-10, 10) for _ in range(256)]
        elif style == 1:
            x = [rng.choice([-1.0, 0.0, 1.0]) for _ in range(256)]
        else:
            x = [rng.choice([-1e30, -1.0, 1e-30, 1.0, 1e30])
                 for _ in range(256)]
        qs = quantize_block(x)
        assert all(-127 <= q <= 127 for q in qs)

    # New reduce exact over the full (u, q) box: extremal corners
    # exhaustively per lane value + random subblocks vs exact sum;
    # old reduce differs exactly when |exact| leaves i16 range.
    for uval in (0, 1, 14, 15):
        for qval in (-127, -1, 0, 1, 127):
            u, q = [uval] * 32, [qval] * 32
            assert new_sum(u, q) == sum(a * b for a, b in zip(u, q))
    wraps = 0
    for _ in range(200000):
        u = [rng.randrange(16) for _ in range(32)]
        q = [rng.randint(-127, 127) for _ in range(32)]
        exact = sum(a * b for a, b in zip(u, q))
        assert new_sum(u, q) == exact
        assert (old_sum(u, q) != exact) == (not -32768 <= exact <= 32767)
        wraps += old_sum(u, q) != exact
    print(f"random subblocks: new exact 200000/200000, "
          f"old wrapped {wraps} (uniform-box rate, not model rate)")
    print("PASS s181 bound: v17 wrap reachable, v18 split-16 exact")


if __name__ == "__main__":
    main()
