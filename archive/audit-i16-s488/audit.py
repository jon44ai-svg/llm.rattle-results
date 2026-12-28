#!/usr/bin/env python3
"""s488 i16 audit: inventory + bounds + adversarial wrap simulation.

Mirrors each i16 shape in shipped engine-v19-kvauto (and checks
decode2/threaded term counts by source scan). i16 wrap simulated
explicitly; oracle is exact Python int. Deterministic.
"""
import re, struct, random, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
def wrap16(v):
    v &= 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v

fails = []
def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond: fails.append(name)

# ---- 1. inventory: fns containing i16 arithmetic per engine ----
for eng in ["engine-v19-kvauto", "engine-v19-kvauto-decode2",
            "archive/engine-v19-kvauto-threaded"]:
    src = (ROOT / eng / "engine.rt").read_text().splitlines()
    cur, fns = "?", {}
    for ln in src:
        m = re.match(r"fn (\w+)", ln)
        if m: cur = m.group(1)
        if re.search(r"Simd::<i16|cast::<i16>|as i16|\[i16|i16;", ln) \
           and not ln.strip().startswith("//"):
            fns[cur] = fns.get(cur, 0) + 1
    print(f"\n{eng}: {sum(fns.values())} i16 lines in {len(fns)} fns")
    for f, n in sorted(fns.items()): print(f"  {f}: {n}")

# ---- 2. bounds + adversarial simulation per shape ----
rng = random.Random(488)
def sim(name, terms_fn, trials=20000):
    """terms_fn(rng, mode) -> list of exact product terms summed in i16."""
    worst, wraps = 0, 0
    for t in range(trials):
        mode = t % 5  # 0 max,1 min,2 alt,3 random,4 sparse-extreme
        terms = terms_fn(mode)
        exact = sum(terms)
        acc = 0
        for x in terms: acc = wrap16(acc + wrap16(x))
        worst = max(worst, abs(exact))
        if acc != exact: wraps += 1
    print(f"{name}: worst|sum|={worst} margin={32767-worst} wraps={wraps}/{trials}")
    return worst, wraps

def q(mode, i):
    return [127, -127, 127 if i % 2 else -127,
            rng.randint(-127, 127), rng.choice([-127, 0, 127])][mode]

# (a) Q4 16-term: nibble [0,15] x q. Sign-aligned extremes:
# max: u=15,q=127; min: u=15,q=-127 (u>=0 so min needs q<0).
def q4_terms(mode):
    out = []
    for i in range(16):
        u = 15 if mode in (0, 1) else rng.randint(0, 15)
        out.append(u * q(mode, i))
    return out
w, wr = sim("Q4 16-term acc/reduce (decode nib64, prefill tlane/n4/rep, orig reduce16)", q4_terms)
check("Q4 bound", w == 30480 and wr == 0)

# (b) Q6 8-term: c in [-32,31] x q. max: c=-32,q=-127 -> +4064;
# min: c=-32,q=127 -> -4064. (c=31 gives smaller |prod|.)
def q6_terms(mode):
    out = []
    for i in range(8):
        if mode == 0: c, qq = -32, -127
        elif mode == 1: c, qq = -32, 127
        else: c, qq = rng.randint(-32, 31), q(mode, i)
        out.append(c * qq)
    return out
w, wr = sim("Q6 8-term acc (decode r32+argmax, prefill tlane/n8/rep/rep_n8)", q6_terms)
check("Q6 bound", w == 32512 and wr == 0)

# (c) Q6 orig paired add: 2 products
w, wr = sim("Q6 orig paired i16 add (q6k_block_t_simd)",
            lambda m: q6_terms(m)[:2])
check("Q6 paired bound", w == 8128 and wr == 0)

# (d) bsums 16 x q
w, wr = sim("bsums reduce16 (quantize_block SIMD; scalar via i32)",
            lambda m: [q(m, i) for i in range(16)])
check("bsums bound", w == 2032 and wr == 0)

# products themselves fit i16
check("product fits", 15*127 < 32768 and 32*127 < 32768,
      f"Q4 {15*127} Q6 {32*127}")

# ---- 3. q=-128 sensitivity (H3): which shapes would wrap ----
print("\nq=-128 sensitivity (producer-contract violation):")
for name, exact in [("Q4 16-term", 16*15*-128), ("Q6 8-term", 8*-32*-128),
                    ("Q6 paired", 2*-32*-128), ("bsums", 16*-128)]:
    print(f"  {name}: exact={exact} i16={wrap16(exact)} "
          f"{'WRAPS' if wrap16(exact)!=exact else 'exact'}")
check("only Q6 8-term wraps at q=-128",
      wrap16(32768) == -32768 and wrap16(16*15*-128) == 16*15*-128)

# ---- 4. quantizer range: qs in [-127,127] under f32 arithmetic ----
f32 = lambda v: struct.unpack('f', struct.pack('f', v))[0]
def nearest_int(v):  # ggml magic, f32
    val = f32(v + 12582912.0)
    return (struct.unpack('I', struct.pack('f', val))[0] & 0x7FFFFF) - 0x400000
def quantize_qs(x):
    amax = max(abs(v) for v in x)
    if amax == 0: return [0]*256
    mx = next(v for v in x if abs(v) == amax)
    iscale = f32(-127.0 / mx)
    return [min(127, nearest_int(f32(iscale * v))) for v in x]

lo = hi = 0; bad = 0; trials = 0
patterns = []
for scale in [1e-36, 1e-20, 1e-6, 1.0, 1e6, 1e20, 3e38]:
    patterns.append([scale]*256)
    patterns.append([-scale]*256)
    patterns.append([scale, -scale]*128)          # amax tie, both signs
    patterns.append([scale] + [-scale*0.999999]*255)
    patterns.append([-scale] + [scale*0.999999]*255)
for t in range(3000):
    s = 10 ** rng.uniform(-35, 38)
    patterns.append([f32(rng.uniform(-1, 1) * s) for _ in range(256)])
for x in patterns:
    if max(abs(v) for v in x) < 3.7615819e-37 and any(x): continue  # guard
    qs = quantize_qs([f32(v) for v in x]); trials += 1
    lo, hi = min(lo, min(qs)), max(hi, max(qs))
    if min(qs) < -127 or max(qs) > 127: bad += 1
print(f"\nquantizer: {trials} blocks, qs range [{lo},{hi}], out-of-range blocks={bad}")
check("quantizer AllQ8 range", bad == 0 and lo >= -127 and hi <= 127)
# analytic slack: |iscale*x| <= 127*(1+2^-22) << 127.5 (round threshold)
print(f"analytic: 127*(1+2^-22) = {127*(1+2**-22):.6f} < 127.5 threshold")

# ---- 5. proved crates pair sums (H5) ----
check("vpmaddubsw Q4 pair", 2*15*127 == 3810)
check("vpmaddubsw Q6 pair", 2*63*127 == 16002)

print("\nRESULT:", "ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
