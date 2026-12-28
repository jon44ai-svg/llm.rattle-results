#!/usr/bin/env python3
"""Emit RepStore sub-alloc sizes (decode order) from GGUF table, as in
perf-hugepages/audit.py. Full-store coverage arithmetic + a capped
subset (RAM) for the bench. Usage: gen_sizes.py [model] [cap_bytes]"""
import struct, sys
p = sys.argv[1] if len(sys.argv) > 1 else \
    '/home/hatch/workspace/models/Qwen3-0.6B-Q4_K_M.gguf'
cap = int(sys.argv[2]) if len(sys.argv) > 2 else 288 << 20
data = open(p, 'rb').read(64 << 20)
magic, ver, nt, nkv = struct.unpack_from('<IIQQ', data, 0); off = 24
assert magic == 0x46554747
def rdstr(off):
    n, = struct.unpack_from('<Q', data, off); off += 8
    return data[off:off+n].decode(), off+n
sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def skipval(off, t):
    if t == 8: return rdstr(off)[1]
    if t == 9:
        et, n = struct.unpack_from('<IQ', data, off); off += 12
        for _ in range(n): off = skipval(off, et)
        return off
    return off + sizes[t]
for _ in range(nkv):
    _, off = rdstr(off); t, = struct.unpack_from('<I', data, off); off += 4
    off = skipval(off, t)
allocs = []
for _ in range(nt):
    name, off = rdstr(off); nd, = struct.unpack_from('<I', data, off); off += 4
    dims = struct.unpack_from('<%dQ' % nd, data, off); off += 8*nd
    typ, _ = struct.unpack_from('<IQ', data, off); off += 12
    if nd != 2: continue
    cols, rows = dims; blocks = cols // 256
    if typ == 12 and cols % 256 == 0 and rows % 64 == 0:
        g = rows // 64
        allocs += [g*blocks*8192, g*blocks*512, g*blocks*512,
                   g*blocks*256, g*blocks*256]
    elif typ == 14 and cols % 256 == 0 and rows % 32 == 0:
        g = rows // 32
        allocs += [g*blocks*8192, g*blocks*512, g*blocks*128]
total = sum(allocs); HP = 2 << 20
# Bump arena: 64B align each sub-alloc in one 2MiB-aligned mapping.
def bumped(al):
    o = 0
    for a in al: o = (o + 63) & ~63; o += a
    return o
full_bump = bumped(allocs)
print(f"full: allocs={len(allocs)} bytes={total} bump_bytes={full_bump} "
      f"pad={full_bump-total} ({100*(full_bump-total)/total:.3f}%)")
print(f"full arena THP-coverable: {full_bump//HP*HP} = "
      f"{100*(full_bump//HP*HP)/total:.1f}% of store; per-alloc cap "
      f"{sum(a//HP*HP for a in allocs)} = "
      f"{100*sum(a//HP*HP for a in allocs)/total:.1f}%")
sub, s = [], 0
for a in allocs:
    if s + a > cap: continue
    sub.append(a); s += a
print(f"subset cap={cap}: allocs={len(sub)} bytes={s} bump={bumped(sub)}")
with open('sizes.h', 'w') as f:
    f.write(f"static const unsigned SUB_N={len(sub)};\n"
            f"static const unsigned SUB_BYTES={s}u;\n"
            "static const unsigned SUB_SIZES[]={"
            + ",".join(map(str, sub)) + "};\n")
