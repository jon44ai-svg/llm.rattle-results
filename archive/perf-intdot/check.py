#!/usr/bin/env python3
"""Compare perf_intdot output (rattle.txt) against oracle.py output
(oracle.txt): quantizer vectors and q8k_main exact, integer row bits
exact vs oracle epilogue mirror, scalar==SIMD on stats lines, and
integer-vs-dequant diffs reported (quantization error, not a gate
beyond a loose sanity bound)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).parent


def kv(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", line))


def main() -> int:
    rattle = (HERE / "rattle.txt").read_text().splitlines()
    oracle = (HERE / "oracle.txt").read_text().splitlines()
    fails: list[str] = []

    def index(lines, prefix):
        out = {}
        for ln in lines:
            if ln.startswith(prefix):
                parts = ln.split()
                key = tuple(parts[1:3]) if prefix == "row " else (parts[1],)
                if prefix == "q8k_main ":
                    key = (kv(ln)["block"],)
                out[key] = ln
        return out

    # Quantizer vectors + main activation: byte-identical lines.
    for prefix in ("qvec ", "q8k_main "):
        r_idx, o_idx = index(rattle, prefix), index(oracle, prefix)
        if set(r_idx) != set(o_idx):
            fails.append(f"{prefix} keys rattle={sorted(r_idx)} oracle={sorted(o_idx)}")
        for k in sorted(set(r_idx) & set(o_idx)):
            if r_idx[k] != o_idx[k]:
                fails.append(f"{prefix}{k} mismatch:\n  rattle: {r_idx[k][:160]}\n  oracle: {o_idx[k][:160]}")
            else:
                print(f"OK {prefix.strip()} {k[0]} exact")

    # Rows: int bits exact vs oracle; dequant close to oracle f64.
    r_rows, o_rows = index(rattle, "row "), index(oracle, "row ")
    for k in sorted(o_rows):
        if k not in r_rows:
            fails.append(f"missing rattle row {k}")
            continue
        rk, ok = kv(r_rows[k]), kv(o_rows[k])
        for field in ("int_scalar_bits", "int_simd_bits"):
            if rk[field] != ok["int_bits"]:
                fails.append(f"row {k} {field}={rk[field]} != oracle {ok['int_bits']}")
        deq_rel = abs(float(rk["dequant"]) - float(ok["dequant_f64"])) / max(1e-30, abs(float(ok["dequant_f64"])))
        if deq_rel > 1e-5:
            fails.append(f"row {k} dequant rel diff vs oracle f64 {deq_rel:.3e}")
        print(f"OK row {k[0]} {k[1]} int={ok['int']} dequant_f64={ok['dequant_f64']} "
              f"diff={ok['diff']} rel_diff={ok['rel_diff']}")

    # Stats: scalar vs SIMD must be bit-identical over every row.
    for ln in rattle:
        if ln.startswith("stats "):
            print(ln)
            if float(kv(ln)["scalar_simd_max_diff"]) != 0.0:
                fails.append(f"scalar != simd: {ln}")
    for ln in rattle:
        if ln.startswith("bench "):
            print(ln)

    if fails:
        print("CHECK FAIL")
        for f in fails:
            print(" -", f)
        return 1
    print("CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
