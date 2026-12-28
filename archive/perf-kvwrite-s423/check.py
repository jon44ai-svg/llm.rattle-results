#!/usr/bin/env python3
"""s423 gates: (1) vector f32->f16 algorithm == scalar
f32_to_f16 semantics, boundary-exhaustive + random;
(2) candidate gen_sha == shipped pins f32/f16 [VM t1]."""
import hashlib, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CAND = os.environ.get("CAND", "/tmp/s423/engine_s423cand")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(ROOT, "engine-v17", "ids_pp128.txt")).read().split())

def scalar(bits):  # engine f32_to_f16 verbatim semantics
    sign = (bits >> 16) & 0x8000; exp = (bits >> 23) & 0xff; frac = bits & 0x7fffff
    if exp == 255: return sign | 0x7c00 | (0x200 if frac else 0)
    e = exp - 112
    if e >= 31: return sign | 0x7c00
    if e <= 0:
        if e < -10: return sign
        m = frac | 0x800000; shift = 14 - e; half = m >> shift
        rem = m & ((1 << shift) - 1); hw = 1 << (shift - 1)
        if rem > hw or (rem == hw and half & 1): half += 1
        return sign | half
    half = (e << 10) | (frac >> 13); rem = frac & 0x1fff
    if rem > 0x1000 or (rem == 0x1000 and half & 1): half += 1
    return sign | half

def vector(bits):  # kv16_store algorithm, lane-wise
    sign = (bits >> 16) & 0x8000; exp = (bits >> 23) & 0xff; frac = bits & 0x7fffff
    e = exp - 112
    e_c = min(max(e, 0), 31)
    half_n = (e_c << 10) | (frac >> 13); rem_n = frac & 0x1fff
    inc_n = (1 if rem_n > 0x1000 else 0) + ((half_n & 1) if rem_n == 0x1000 else 0)
    shift = min(max(14 - e, 1), 25); m = frac | 0x800000
    half_s = m >> shift; rem_s = m & ((1 << shift) - 1); hw = 1 << (shift - 1)
    inc_s = (1 if rem_s > hw else 0) + ((half_s & 1) if rem_s == hw else 0)
    mag = (half_n + inc_n) if e > 0 else (0 if e < -11 else half_s + inc_s)
    if e > 30: mag = 0x7c00
    if exp == 255: mag = 0x7c00 | (0x200 if frac else 0)
    return sign | mag

def model():
    bad = n = 0
    fracs = [0,1,0xfff,0x1000,0x1001,0x1fff,0x2000,0x3fffff,0x400000,
             0x7efff,0x7f000,0x7ffff,0x7fffff]
    fracs += [x for k in range(24) for x in ((1<<k)-1, 1<<k, (1<<k)+1) if x <= 0x7fffff]
    for sign in (0, 1):
        for exp in range(256):
            for fr in fracs:
                b = (sign<<31)|(exp<<23)|fr; n += 1
                if scalar(b) != vector(b): bad += 1; print("MISMATCH", hex(b))
    rng = random.Random(423)
    for _ in range(2_000_000):
        b = rng.getrandbits(32); n += 1
        if scalar(b) != vector(b): bad += 1; print("MISMATCH", hex(b))
    print(f"model: {n} patterns, {bad} mismatches")
    return bad == 0

def engine():
    ok = True
    for kv, want in (("f32","6f9867799d6f"), ("f16","4a9dee8c4031")):
        r = subprocess.run(["taskset","-c","3",CAND,MODEL,"--ids",IDS,
                            "--gen","128","--chunk","128","--kv",kv],
                           capture_output=True,text=True,timeout=900)
        ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
        got = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
        tim = [ln for ln in r.stdout.splitlines() if ln.startswith("timing ")]
        print(f"kv={kv} rc={r.returncode} gen_sha={got} want={want} {tim}")
        ok &= r.returncode == 0 and got == want
    return ok

if __name__ == "__main__":
    print(f"loadavg={os.getloadavg()} [VM t1]")
    ok = model() & engine()
    print("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
