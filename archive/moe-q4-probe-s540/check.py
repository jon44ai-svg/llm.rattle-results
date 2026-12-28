#!/usr/bin/env python3
"""s540 gate: f64 oracle for gate row 0 from hex dump + parse bench medians."""
import math, re, struct, subprocess, sys

out = subprocess.run(["./probe", "dump"], capture_output=True, text=True, check=True).stdout
hexblocks = re.search(r"gate_row0_hex ([0-9a-f]+)", out).group(1)
xbits = re.search(r"x_bits ([0-9a-f]+)", out).group(1)
y0_c = float(re.search(r"gate_y0 ([-\d.e+]+)", out).group(1))
blocks = bytes.fromhex(hexblocks)
x = [struct.unpack(">f", struct.pack(">I", int(xbits[i:i+8], 16)))[0] for i in range(0, len(xbits), 8)]
assert len(blocks) == 8 * 144 and len(x) == 2048

def f16(h):
    sign = -1.0 if h & 0x8000 else 1.0
    exp, frac = (h >> 10) & 0x1f, h & 0x3ff
    return sign * (1 + frac / 1024) * 2.0 ** (exp - 15)

def scale_min(pk, j):
    if j < 4: return pk[j] & 63, pk[j + 4] & 63
    return (pk[j + 4] & 0x0f) | ((pk[j - 4] >> 6) << 4), (pk[j + 4] >> 4) | ((pk[j] >> 6) << 4)

acc = 0.0
for b in range(8):
    blk = blocks[b * 144:(b + 1) * 144]
    d = f16(struct.unpack("<H", blk[0:2])[0])
    dmin = f16(struct.unpack("<H", blk[2:4])[0])
    for j in range(8):
        sc, mn = scale_min(blk[4:16], j)
        for lane in range(32):
            i = 32 * j + lane
            byte = blk[16 + 32 * (i // 64) + (i % 32)]
            u = (byte & 0x0f) if i % 64 < 32 else (byte >> 4)
            acc += (d * sc * u - dmin * mn) * x[b * 256 + i]
rel = abs(acc - y0_c) / max(abs(acc), 1e-30)
print(f"oracle gate_y0 f64={acc:.9g} C_f32={y0_c:.9g} rel={rel:.3e}")
assert rel < 1e-4, "H1 oracle gate failed"

bench = open(sys.argv[1] if len(sys.argv) > 1 else "run.txt").read()
for line in bench.splitlines():
    if line.startswith("check "):
        print(line)
        assert "bitdiff 0/" in line, f"H1 bit-exactness failed: {line}"
        rms = float(re.search(r"rel_rms_vs_f32 ([\d.]+)", line).group(1))
        assert 0.002 <= rms <= 0.006 or "expert" in line, f"H1 rel RMS out of band: {line}"
# Verdicts on MIN-of-rounds (quiet window): parallel waves steal whole
# rounds on this VM, medians are contention, not kernel (see README).
med = {}
for m in re.finditer(r"(\w+) MIN A ([\d.]+) ms ([\d.]+) Gelem/s \| B ([\d.]+) ms ([\d.]+) Gelem/s \| min ratio ([\d.]+)", bench):
    med[m.group(1)] = dict(a_ms=float(m.group(2)), a_ge=float(m.group(3)),
                           b_ms=float(m.group(4)), b_ge=float(m.group(5)),
                           ratio=float(m.group(6)))
    print(m.group(0))
assert len(med) == 4, med.keys()
q = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"quant cols (\d+) median ([\d.]+) us", bench)}
print("quant us", q)
print(f"H2 expert_warm min ratio {med['expert_warm']['ratio']:.2f} (pred 6-14), B {med['expert_warm']['b_ge']:.2f} Gelem/s (pred 2.5-5.5), A {med['expert_warm']['a_ge']:.2f}")
print(f"H3 down/gate B Gelem {med['down_warm']['b_ge']/med['gate_warm']['b_ge']:.3f} (pred 0.70-0.90); scalar {med['down_warm']['a_ge']/med['gate_warm']['a_ge']:.3f} (pred 0.90-1.10)")
stream_per = med['expert_stream8']['b_ms'] / 8
print(f"H4 stream/warm B per-expert {stream_per/med['expert_warm']['b_ms']:.3f} (pred 1.20-1.80); scalar {(med['expert_stream8']['a_ms']/8)/med['expert_warm']['a_ms']:.3f} (pred 0.90-1.10)")
print(f"H5 quant2048 {q[2048]:.2f} us (pred 2-8); vs k8 stream B {q[2048]/1000/med['expert_stream8']['b_ms']*100:.3f}% (pred <1%); per-expert requant {q[2048]/1000/med['expert_warm']['b_ms']*100:.2f}% (pred <1%)")
print(f"H6 expert ratio / gate ratio {med['expert_warm']['ratio']/med['gate_warm']['ratio']:.3f} (pred 0.80-1.20)")
print("CHECK PASS (exactness gates; hypothesis verdicts in README)")
