#!/usr/bin/env python3
"""Build perf_prefill.rt = perf-intdot head (GGUF walk, Q8_K quantizer,
scalar/SIMD block dots, row dots -- verbatim) + prefill_body.rt.

Cut point: perf_intdot.rt's quantizer test vectors; everything above
(make_x/make_acts included) is kept unchanged so the matvec reference
is exactly the perf-intdot kernel.
"""
import pathlib

here = pathlib.Path(__file__).parent
src = (here.parent / "perf-intdot" / "perf_intdot.rt").read_text()
marker = "// ---- Quantizer test vectors"
head, sep, _ = src.partition(marker)
assert sep, "cut marker not found in perf_intdot.rt"
# Retitle the header comment's first lines are kept as provenance;
# prefill_body.rt explains the appended part.
body = (here / "prefill_body.rt").read_text()
out = head + body
(here / "perf_prefill.rt").write_text(out)
print(f"perf_prefill.rt: {len(out.splitlines())} lines "
      f"(head {len(head.splitlines())} + body {len(body.splitlines())})")
