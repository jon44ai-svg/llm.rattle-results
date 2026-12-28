#!/usr/bin/env python3
"""Alignment audit: repacked-store sub-allocations implied by the GGUF
tensor table + engine-v17 convert_q4_nib64/convert_q6 layouts.
Usage: audit.py [model.gguf]"""
import struct, sys, collections
p = sys.argv[1] if len(sys.argv) > 1 else \
    '/home/hatch/workspace/models/Qwen3-0.6B-Q4_K_M.gguf'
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
allocs = []  # (bytes, kind)
q4 = q6 = 0
for _ in range(nt):
    name, off = rdstr(off); nd, = struct.unpack_from('<I', data, off); off += 4
    dims = struct.unpack_from('<%dQ' % nd, data, off); off += 8*nd
    typ, _ = struct.unpack_from('<IQ', data, off); off += 12
    if nd != 2: continue
    cols, rows = dims  # GGUF dims are (cols, rows) for weights
    blocks = cols // 256
    if typ == 12 and cols % 256 == 0 and rows % 64 == 0:
        g = rows // 64; q4 += 1
        allocs += [(g*blocks*8192, 'q4.u'), (g*blocks*512, 'q4.scales'),
                   (g*blocks*512, 'q4.mins'), (g*blocks*256, 'q4.d'),
                   (g*blocks*256, 'q4.dmin')]
    elif typ == 14 and cols % 256 == 0 and rows % 32 == 0:
        g = rows // 32; q6 += 1
        allocs += [(g*blocks*8192, 'q6.c'), (g*blocks*512, 'q6.scales'),
                   (g*blocks*128, 'q6.d')]
total = sum(a for a, _ in allocs)
print(f"q4_tensors={q4} q6_tensors={q6} sub_allocs={len(allocs)} "
      f"repacked_bytes={total}")
for thr in (128 << 10, 512 << 10, 2 << 20, 4 << 20):
    sel = [a for a, _ in allocs if a >= thr]
    print(f"allocs >= {thr>>10} KiB: {len(sel)} holding "
          f"{sum(sel)} B = {100*sum(sel)/total:.1f}% of store")
# Upper bound on THP coverage if every alloc were 2MiB-aligned and advised:
# only whole 2MiB spans inside an alloc can collapse.
cover = sum(a // (2 << 20) * (2 << 20) for a, _ in allocs)
print(f"max THP-coverable (per-alloc whole 2MiB spans): {cover} B "
      f"= {100*cover/total:.1f}% of store")
print("size histogram (KiB: count):",
      dict(sorted(collections.Counter(a >> 10 for a, _ in allocs).items())))
print("by kind:", {k: (len(v), sum(v)) for k, v in
      ((k, [a for a, kk in allocs if kk == k])
       for k in sorted({kk for _, kk in allocs}))})
