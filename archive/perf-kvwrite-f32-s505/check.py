#!/usr/bin/env python3
"""s505 H1/H2-scope: (a) bit-model of chunk+tail copy vs
scalar for all d 1..=300, adversarial patterns, sentinels;
(b) diff-scope: candidate engine.rt differs from shipped
only inside the d!=128 fallback hunk (prefix/suffix around
the hunk byte-identical). Run after transform.py."""
import hashlib, os, random, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SPECIAL = [0x00000000, 0x80000000, 0x00000001, 0x807fffff,
           0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001,
           0xffc12345, 0x7f7fffff, 0x00800000, 0x3f800000,
           0xbf800000, 0xdeadbeef]
SENT = 0xa5a5a5a5

def scalar(k, v, kc, vc, base, j, d):
    for i in range(d):
        kc[base + i] = k[j * d + i]
        vc[base + i] = v[j * d + i]

def chunked(k, v, kc, vc, base, j, d):
    i = 0
    while i + 16 <= d:
        kc[base + i:base + i + 16] = k[j * d + i:j * d + i + 16]
        vc[base + i:base + i + 16] = v[j * d + i:j * d + i + 16]
        i += 16
    while i < d:
        kc[base + i] = k[j * d + i]
        vc[base + i] = v[j * d + i]
        i += 1

def model():
    rng = random.Random(505)
    cases = 0
    for d in range(1, 301):
        for (nkv, cap, pos, li) in [(8, 256, 0, 0),
                                    (8, 256, 255, 2),
                                    (4, 64, 17, 3),
                                    (1, 1, 0, 0),
                                    (16, 64, 63, 1)]:
            k = [rng.choice(SPECIAL) if rng.random() < 0.3
                 else rng.getrandbits(32)
                 for _ in range(nkv * d)]
            v = [rng.choice(SPECIAL) if rng.random() < 0.3
                 else rng.getrandbits(32)
                 for _ in range(nkv * d)]
            size = ((li * nkv + nkv - 1) * cap + pos + 1) * d
            for fn in (scalar, chunked):
                kc = [SENT] * size
                vc = [SENT] * size
                for j in range(nkv):
                    base = ((li * nkv + j) * cap + pos) * d
                    fn(k, v, kc, vc, base, j, d)
                if fn is scalar:
                    ref = (kc, vc)
                else:
                    assert (kc, vc) == ref, (d, nkv, cap, pos, li)
            cases += 1
    # float round-trip sanity: patterns are bit patterns,
    # copy must not canonicalise NaN payloads (model above
    # is integer identity; assert struct view agrees)
    for bits in SPECIAL:
        f = struct.unpack("<f", struct.pack("<I", bits))[0]
        back = struct.unpack("<I", struct.pack("<f", f))[0]
        if bits & 0x7f800000 != 0x7f800000 or not bits & 0x7fffff:
            assert back == bits, hex(bits)
    print(f"H1 model: {cases} cases (d 1..300 x 5 shapes), "
          f"0 mismatches, sentinels intact")

def scope():
    shipped = open(os.path.join(
        ROOT, "engine-v19-kvauto", "engine.rt")).read()
    cand = open(os.path.join(HERE, "engine.rt")).read()
    # common prefix/suffix must cover everything except a
    # window inside qk_norm_rope_kv's d!=128 fallback
    p = 0
    while p < min(len(shipped), len(cand)) and shipped[p] == cand[p]:
        p += 1
    s = 0
    while (s < min(len(shipped), len(cand)) - p
           and shipped[-1 - s] == cand[-1 - s]):
        s += 1
    ship_mid = shipped[p:len(shipped) - s]
    cand_mid = cand[p:len(cand) - s]
    anchor = shipped.index("fn qk_norm_rope_kv")
    d128 = shipped.index("let half = 64usize;", anchor)
    assert anchor < p < d128, (anchor, p, d128)
    assert len(shipped) - s <= d128, (len(shipped) - s, d128)
    # f16 scalar conversion preserved verbatim in candidate
    assert cand_mid.count("f32_to_f16(k[j * d + i])") == 1
    assert cand_mid.count("f32_to_f16(v[j * d + i])") == 1
    assert cand_mid.count("Simd::<f32, 16>::from_slice") == 2
    print(f"H2 scope: diff window shipped {len(ship_mid)}B -> "
          f"cand {len(cand_mid)}B, entirely inside d!=128 "
          f"fallback (before 'let half = 64'); prefix "
          f"{p}B + suffix {s}B byte-identical; cand sha256 "
          f"{hashlib.sha256(cand.encode()).hexdigest()[:12]}")

if __name__ == "__main__":
    model()
    scope()
    print("check OK")
