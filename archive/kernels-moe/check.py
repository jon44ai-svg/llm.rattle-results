#!/usr/bin/env python3
"""Gate check for s113 MoE probe. Run from kernels-moe/ after
build.sh and oracle.py: dequant bits vs gguf-py (all four types),
routing + MoE output vs f64 oracle, mixed-type expert, guards.
Synthetic only; no model download."""
import math
import struct
import subprocess
import sys

import oracle


def main() -> int:
    out = subprocess.run(["./moe_probe", "check"], capture_output=True,
                         text=True, check=True).stdout
    lines = out.splitlines()
    for line in lines:
        if not line.startswith(("y ", "ym ")):
            print(line)
    if "FAIL" in out:
        print("FAIL: probe reported failure")
        return 1

    # 1. Dequant bit-identical vs gguf-py, all four types.
    for type_id, (elems, nbytes) in sorted(oracle.TYPES.items()):
        raw = open(f"deq_{type_id}.bin", "rb").read()
        got = open(f"deq_{type_id}.out.bin", "rb").read()
        ref = oracle.gguf_py_dequant(type_id, raw)
        if ref is None:
            print("FAIL: gguf-py unavailable, dequant gate cannot run")
            return 1
        ref_bytes = ref.astype("<f4").tobytes()
        n_blocks = len(raw) // nbytes
        if got != ref_bytes:
            a = struct.unpack(f"<{len(got) // 4}f", got)
            b = struct.unpack(f"<{len(ref_bytes) // 4}f", ref_bytes)
            bad = [i for i in range(len(a)) if a[i] != b[i]]
            print(f"FAIL dequant {oracle.NAMES[type_id]}: "
                  f"{len(bad)}/{len(a)} differ, first {bad[:5]}")
            return 1
        print(f"dequant {oracle.NAMES[type_id]} bit-identical to gguf-py: "
              f"{n_blocks * elems}/{n_blocks * elems} elem "
              f"({n_blocks} blocks)")

    # 2. Routing + MoE output vs f64 oracle.
    case = oracle.generate_case()
    ids_ref, w_ref, g_ref, y_ref = oracle.forward_f64(case)
    route_line = next(l for l in lines if l.startswith("route "))
    got_w = {}
    for tok in route_line.split()[1:]:
        eid, w = tok.split(":")
        got_w[int(eid)] = float(w)
    if sorted(got_w) != sorted(ids_ref):
        print(f"FAIL route ids {sorted(got_w)} != oracle {sorted(ids_ref)}")
        return 1
    w_err = max(abs(got_w[i] - w) for i, w in zip(ids_ref, w_ref))
    w_sum = sum(got_w.values())
    g_got = float(next(l for l in lines
                       if l.startswith("shared_gate ")).split()[1])
    print(f"route ids {sorted(got_w)} weight max err {w_err:.3e} "
          f"sum {w_sum:.9f} shared_gate err {abs(g_got - g_ref):.3e}")
    if w_err >= 1e-6 or abs(w_sum - 1.0) >= 1e-6 or abs(g_got - g_ref) >= 1e-6:
        print("FAIL routing gate")
        return 1

    y = {}
    ym = {}
    for line in lines:
        if line.startswith("y "):
            _, i, v = line.split()
            y[int(i)] = float(v)
        elif line.startswith("ym "):
            _, i, v = line.split()
            ym[int(i)] = float(v)
    max_abs = max(abs(y[i] - y_ref[i]) for i in range(oracle.HIDDEN))
    rms_rel = math.sqrt(
        sum((y[i] - y_ref[i]) ** 2 for i in range(oracle.HIDDEN))
        / sum(v * v for v in y_ref))
    print(f"moe output vs f64 oracle: max abs err {max_abs:.3e} "
          f"rms rel err {rms_rel:.3e}")
    if max_abs >= 0.01 or rms_rel >= 1e-3:
        print("FAIL moe output gate")
        return 1

    diff = float(next(l for l in lines
                      if l.startswith("routed_vs_dense")).split()[1])
    print(f"routed vs dense max abs diff {diff:.3e}")
    if diff != 0.0:
        print("FAIL routed/dense equality")
        return 1

    # 3. Mixed-type expert (gate Q4_K, up Q5_K, down Q8_0).
    mixed = {"type": None}
    gate = oracle.matvec_f64(12, case["experts"][0]["gate"],
                             oracle.INTER, oracle.HIDDEN, case["x"])
    up = oracle.matvec_f64(13, case["experts"][1]["up"],
                           oracle.INTER, oracle.HIDDEN, case["x"])
    act = [(g * oracle.sigmoid(g)) * u for g, u in zip(gate, up)]
    ym_ref = oracle.matvec_f64(8, case["experts"][3]["down"],
                               oracle.HIDDEN, oracle.INTER, act)
    del mixed
    m_abs = max(abs(ym[i] - ym_ref[i]) for i in range(oracle.HIDDEN))
    print(f"mixed-type expert vs f64 oracle: max abs err {m_abs:.3e}")
    if m_abs >= 0.01:
        print("FAIL mixed-type gate")
        return 1

    # 4. Ties + guards.
    tie = next(l for l in lines if l.startswith("tie "))
    if "ids 0 1" not in tie:
        print(f"FAIL tie routing: {tie}")
        return 1
    expect = {"unknown_type": -1, "bad_shape_q4k": -2, "bad_shape_q8": -2,
              "k_zero": -3, "k_too_big": -3, "bad_dim": -4}
    for line in lines:
        if line.startswith("guard "):
            _, name, _, rc = line.split()
            if expect.get(name) != int(rc):
                print(f"FAIL guard {name}: rc {rc} != {expect.get(name)}")
                return 1
    print("tie routing + all guard codes as expected")
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
