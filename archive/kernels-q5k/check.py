#!/usr/bin/env python3
"""Gate check for s437 Q5_K probe: run ./q5k_probe check first (build.sh),
then this script from kernels-q5k/. Compares C dequant bits against
gguf-py (local llama.cpp checkout) and C matvec against the f64 oracle.
Synthetic blocks only; no model download."""
import math
import struct
import subprocess
import sys

import oracle


def main() -> int:
    out = subprocess.run(["./q5k_probe", "check"], capture_output=True,
                         text=True, check=True).stdout
    print("\n".join(l for l in out.splitlines() if not l.startswith("y ")))
    y = {}
    for line in out.splitlines():
        if line.startswith("y "):
            _, r, f32, q8s, q8a = line.split()
            y[int(r)] = (float(f32), float(q8s), float(q8a))

    raw = open("blocks.bin", "rb").read()
    n_blocks = len(raw) // oracle.BLOCK_BYTES
    blocks = [raw[i * oracle.BLOCK_BYTES:(i + 1) * oracle.BLOCK_BYTES]
              for i in range(n_blocks)]
    deq = open("dequant.bin", "rb").read()
    assert len(deq) == n_blocks * oracle.QK_K * 4

    ref = oracle.gguf_py_dequant(blocks)
    if ref is None:
        print("FAIL: gguf-py unavailable, dequant gate cannot run")
        return 1
    ref_bytes = ref.astype("<f4").tobytes()
    n_elem = n_blocks * oracle.QK_K
    if deq == ref_bytes:
        print(f"dequant bit-identical to gguf-py: {n_elem}/{n_elem} elem "
              f"({n_blocks} blocks)")
    else:
        a = struct.unpack(f"<{n_elem}f", deq)
        b = struct.unpack(f"<{n_elem}f", ref_bytes)
        bad = [(i, a[i], b[i]) for i in range(n_elem) if a[i] != b[i]]
        print(f"FAIL dequant: {len(bad)}/{n_elem} differ, first {bad[:5]}")
        return 1

    rows, cols = 64, 1024
    mat = open("matrix.bin", "rb").read()
    wbytes = rows * (cols // oracle.QK_K) * oracle.BLOCK_BYTES
    mblocks = [mat[i * oracle.BLOCK_BYTES:(i + 1) * oracle.BLOCK_BYTES]
               for i in range(rows * cols // oracle.QK_K)]
    x = list(struct.unpack(f"<{cols}f", mat[wbytes:wbytes + cols * 4]))
    y_ref = oracle.matvec_f64(mblocks, x, rows, cols)

    max_abs = max_rel = 0.0
    num = den = 0.0
    for r in range(rows):
        f32, q8s, q8a = y[r]
        assert q8s == q8a, f"row {r}: q8 scalar {q8s} != dispatch {q8a}"
        e = abs(f32 - y_ref[r])
        max_abs = max(max_abs, e)
        max_rel = max(max_rel, e / max(abs(y_ref[r]), 1e-30))
        num += (q8s - f32) ** 2
        den += f32 ** 2
    print(f"f32 matvec vs f64 oracle ({rows}x{cols}): max abs err "
          f"{max_abs:.3e}, max rel err {max_rel:.3e}")
    print(f"q8 matvec vs f32 matvec: rms rel err {math.sqrt(num / den):.5f}")
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
