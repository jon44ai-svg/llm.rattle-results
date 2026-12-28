#!/usr/bin/env python3
"""s448 exact Python sim of the NEON SDOT engine path. [VM x86]

Simulates SDOT lane semantics, s135 layouts (R=4 interleave), f32
epilogue op order, instrumented op counts, dispatch policy, and
repack traffic arithmetic. Proves arithmetic/policy only; this VM
cannot bench NEON and no phone speed is claimed.
"""
import random, struct, sys

f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
bits = lambda x: struct.pack('<f', x)
rng = random.Random(448)
fails = []
def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond: fails.append(name)

# ---- SDOT: acc[l] += sum_{k=0..3} a[4l+k]*b[4l+k], i32 lanes ----
def sdot(acc, a, b, cnt):
    cnt['sdot'] += 1
    return [acc[l] + sum(a[4*l+k]*b[4*l+k] for k in range(4)) for l in range(4)]

def vpadd_tree(accs, cnt):
    # pairwise vpaddq reduction of 4-lane accumulators -> lane sums list
    cur = accs[:]
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur)-1, 2):
            cnt['vpadd'] += 1
            nxt.append([cur[i][l] + cur[i+1][l] for l in range(4)])
        if len(cur) % 2: nxt.append(cur[-1])
        cur = nxt
    return cur[0]

# ---- Q4_K block: u[256] nibbles 0..15, scales/mins[8] 0..63 ----
# s135 layout: qs[j*16+k] low=u[j*32+k], high=u[j*32+16+k]
def q4_pack(u):
    return [(u[j*32+k] | (u[j*32+16+k] << 4)) for j in range(8) for k in range(16)]

def q4_sim(u, scales, mins, q, cnt):
    qs = q4_pack(u)
    bsums = [sum(q[16*i:16*i+16]) for i in range(16)]
    D = []  # per-subblock centered dot D'[j]
    for j in range(8):
        packed = qs[j*16:(j+1)*16]; cnt['loads'] += 1
        lo = [p & 0xF for p in packed]; cnt['unpack'] += 1        # vand
        hi = [p >> 4 for p in packed]; cnt['unpack'] += 1         # vshr
        lo = [v - 8 for v in lo]; cnt['unpack'] += 1              # vsub (center)
        hi = [v - 8 for v in hi]; cnt['unpack'] += 1
        acc = sdot([0]*4, lo, q[j*32:j*32+16], cnt)
        acc = sdot(acc, hi, q[j*32+16:j*32+32], cnt)
        D.append(sum(acc))  # horizontal sum of the 4 lanes
    # S = sum_j scale_j*(D'[j] + 8*sum q in subblock j); M via bsums
    S = sum(scales[j] * (D[j] + 8*(bsums[2*j] + bsums[2*j+1])) for j in range(8))
    M = sum(mins[j] * (bsums[2*j] + bsums[2*j+1]) for j in range(8))
    return S, M

def q4_oracle(u, scales, mins, q):
    S = sum(scales[j] * sum(u[j*32+i]*q[j*32+i] for i in range(32)) for j in range(8))
    M = sum(mins[j] * sum(q[j*32:j*32+32]) for j in range(8))
    return S, M

# ---- Q6_K block: u[256] 0..63, scales[16] i8; centered c=u-32 ----
def q6_sim(u, scales, q, cnt):
    c = [v - 32 for v in u]
    D = []
    for j in range(16):
        vec = c[j*16:(j+1)*16]; cnt['loads'] += 1
        acc = sdot([0]*4, vec, q[j*16:(j+1)*16], cnt)
        D.append(sum(acc))
    return sum(scales[j]*D[j] for j in range(16))  # T

def q6_oracle(u, scales, q):
    return sum(scales[j] * sum((u[j*16+i]-32)*q[j*16+i] for i in range(16))
               for j in range(16))

# ---- cases ----
def qvec(kind):
    return {'+127':[127]*256, '-127':[-127]*256, '0':[0]*256,
            'alt':[127 if i % 2 else -127 for i in range(256)],
            'rand':[rng.randint(-127,127) for _ in range(256)]}[kind]

cases = []
for kind in ['+127','-127','0','alt','rand','rand','rand']:
    cases.append((kind, [rng.randint(0,15) for _ in range(256)],
                  [rng.randint(0,63) for _ in range(8)],
                  [rng.randint(0,63) for _ in range(8)],
                  [rng.randint(0,63) for _ in range(256)],
                  [rng.randint(-128,127) for _ in range(16)], qvec(kind)))
# bound-pinning: extremes aligned for max |S|, |T|
cases.append(('bound+', [15]*256, [63]*8, [63]*8, [63]*256, [127]*16, [127]*256))
cases.append(('bound-', [15]*256, [63]*8, [63]*8, [0]*256, [127]*16, [-127]*256))
cases.append(('boundT', [15]*256, [63]*8, [0]*8, [63]*256, [-128]*16, [-127]*256))
for _ in range(2000):
    cases.append(('rand', [rng.randint(0,15) for _ in range(256)],
                  [rng.randint(0,63) for _ in range(8)],
                  [rng.randint(0,63) for _ in range(8)],
                  [rng.randint(0,63) for _ in range(256)],
                  [rng.randint(-128,127) for _ in range(16)], qvec('rand')))

maxS = maxT = 0; epi_diff = reassoc_diff = 0; cnt4 = cnt6 = None
for kind, u4, sc, mn, u6, sc6, q in cases:
    c4 = {'loads':0,'unpack':0,'sdot':0,'vpadd':0}
    S, M = q4_sim(u4, sc, mn, q, c4); So, Mo = q4_oracle(u4, sc, mn, q)
    c6 = {'loads':0,'unpack':0,'sdot':0,'vpadd':0}
    T = q6_sim(u6, sc6, q, c6); To = q6_oracle(u6, sc6, q)
    assert (S, M, T) == (So, Mo, To), (kind, S, So, M, Mo, T, To)
    maxS, maxT = max(maxS, abs(S)), max(maxT, abs(T))
    cnt4, cnt6 = c4, c6
    # H2: pinned-order f32 epilogue sim vs oracle mirror; reassoc variant
    d, dmin, dq8 = f32(rng.uniform(-2,2)), f32(rng.uniform(-2,2)), f32(rng.uniform(0.001,0.1))
    pinned = f32(dq8 * f32(f32(d*S) - f32(dmin*M)))
    mirror = f32(dq8 * f32(f32(d*So) - f32(dmin*Mo)))
    reassoc = f32(f32(f32(dq8*d)*S) - f32(f32(dq8*dmin)*M))
    if bits(pinned) != bits(mirror): epi_diff += 1
    if bits(pinned) != bits(reassoc): reassoc_diff += 1
    q6p = f32(f32(dq8*d) * T)
    assert bits(q6p) == bits(f32(f32(dq8*d) * To))

n = len(cases)
check('H1 exact S/M/T', True, f'{n} cases diff=0 max|S|={maxS} max|T|={maxT} '
      f'(bounds 30.7M/132M, i32 headroom x{2**31//max(maxS,maxT)})')
check('H2 epilogue pinned bit-identical', epi_diff == 0, f'{n} cases')
check('H2 reassociation differs somewhere', reassoc_diff > 0,
      f'{reassoc_diff}/{n} cases differ in bits -> op order must be pinned')
# s134 counts Q4 unpack as 16/block (vand/vshr+vsub per half = 2/half
# counting center fused); sim counts vand,vshr,vsub,vsub = 4/subblock.
check('H3 op counts Q4', cnt4 == {'loads':8,'unpack':32,'sdot':16,'vpadd':0}, str(cnt4))
check('H3 op counts Q6', cnt6 == {'loads':16,'unpack':0,'sdot':16,'vpadd':0}, str(cnt6))

# ---- H4 dispatch policy ----
def dispatch(hwcap_dp, hwcap_i8mm, override):
    if override == 'scalar': return ('scalar', 'override')
    if override in ('neon-sdot','neon-usdot'):
        ok = hwcap_dp and (override == 'neon-sdot' or hwcap_i8mm)
        return (override, 'override') if ok else ('scalar', 'warn-fallback')
    if override is not None: return ('scalar', 'warn-fallback')
    if hwcap_dp and hwcap_i8mm: return ('neon-usdot-eligible', 'static')
    if hwcap_dp: return ('neon-sdot', 'static')
    return ('scalar', 'static')

bad = 0; table = []
for dp in (0,1):
    for i8 in (0,1):
        for ov in (None,'scalar','neon-sdot','neon-usdot','bogus'):
            rung, src = dispatch(dp, i8, ov); table.append((dp,i8,ov,rung,src))
            if 'sdot' in rung and not dp: bad += 1
            if 'usdot' in rung and not (dp and i8): bad += 1
            if ov == 'scalar' and rung != 'scalar': bad += 1
check('H4 dispatch safety', bad == 0, f'{len(table)} combos, 0 unsafe selections')
for r in table: print('   dispatch dp=%d i8mm=%d override=%s -> %s (%s)' % r)

# ---- H5 traffic arithmetic (modelled) ----
q4b, q6b = 1_490_944, 837_120
orig = q4b*144 + q6b*210; rep = q4b*152 + q6b*276
print(f'   orig {orig/1e6:.1f} MB repacked {rep/1e6:.1f} MB ({rep/orig-1:+.1%}); '
      f'@20GB/s modelled ceiling orig {20e9/orig:.1f} vs repacked {20e9/rep:.1f} tok/s')
check('H5 traffic totals', abs(orig/1e6-390.5) < 0.6 and abs(rep/1e6-457.7) < 0.6,
      'reproduces s135 totals within rounding')

# ---- H6 R=4 interleave + pad row ----
rows = 6  # pads to 8
blocks = [([rng.randint(0,15) for _ in range(256)],
           [rng.randint(0,63) for _ in range(8)],
           [rng.randint(0,63) for _ in range(8)]) for _ in range(rows)]
blocks += [([0]*256, [0]*8, [0]*8)] * 2  # canonical zero pad blocks
q = qvec('rand')
ok = True
for g in range(0, 8, 4):
    grp = blocks[g:g+4]
    # interleave [j][k][row] packed bytes, then deinterleave per row
    packed = [[q4_pack(grp[r][0])[j*16+k] for r in range(4)]
              for j in range(8) for k in range(16)]
    for r in range(4):
        u = [0]*256
        for j in range(8):
            for k in range(16):
                p = packed[j*16+k][r]
                u[j*32+k], u[j*32+16+k] = p & 0xF, p >> 4
        c = {'loads':0,'unpack':0,'sdot':0,'vpadd':0}
        S, M = q4_sim(u, grp[r][1], grp[r][2], q, c)
        if (S, M) != q4_oracle(grp[r][0], grp[r][1], grp[r][2], q): ok = False
        if g + r >= rows and (S, M) != (0, 0): ok = False
check('H6 R=4 interleave + pad=0', ok, '6 rows padded to 8, all exact')

print('RESULT', 'FAIL ' + ','.join(fails) if fails else f'PASS all ({n} block cases)')
sys.exit(1 if fails else 0)
