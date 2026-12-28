#!/usr/bin/env python3
"""perf_prefill3.rt = perf-intdot head + perf-prefill kernels
(up to its Correctness section: rep/naive/tlane/tlane4 verbatim,
same recipe as perf-prefill2) + generated variants.rt + harness.rt.
Only the 6 n4 unpack variants are exercised; tlane/naive are
present for the matmat_rep reference path's shared helpers."""
import pathlib, subprocess, sys
here = pathlib.Path(__file__).parent
subprocess.run([sys.executable, str(here / "gen.py")], check=True)
src = (here.parent / "perf-intdot" / "perf_intdot.rt").read_text()
head, sep, _ = src.partition("// ---- Quantizer test vectors")
assert sep
body = (here.parent / "perf-prefill" / "prefill_body.rt").read_text()
kernels, sep, _ = body.partition("// ---- Correctness ----")
assert sep
out = head + kernels + (here / "variants.rt").read_text() + (here / "harness.rt").read_text()
(here / "perf_prefill3.rt").write_text(out)
print(f"perf_prefill3.rt: {len(out.splitlines())} lines")
