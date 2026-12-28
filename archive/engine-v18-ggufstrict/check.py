#!/usr/bin/env python3
"""s240 gates for engine-v18-ggufstrict [VM t1].

1. Full s236 metadata_probes suite (106 cases) against the
   candidate, with exactly the six duplicate/overlap `gap` cases
   flipped to reject; every other verdict must match v17
   characterization (control/decide accept, reject/gap as pinned).
2. Extra cases the probes don't cover: duplicate unknown key,
   duplicate tensor with identical valid dims, partial overlap
   (offset strictly inside another tensor), adjacent-extent
   control (base layout already adjacent; gap-0 explicit).
3. Real model: pp128/gen128 gen_sha == 6f9867799d6f (bit-
   identical valid path), Paris prompt correct.

Usage: python3 check.py [--engine PATH] [--model PATH]
Engine defaults to /tmp/s240/engine_v18_ggufstrict (build.sh OUT).
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

FLIP = {"duplicate-kv-bad-second", "duplicate-arch-bad-second",
        "duplicate-tensor-bad-second", "tensor-offsets-all-zero",
        "tensor-offset-alias-embd", "duplicate-alignment-bad-second"}

# token_embd.weight: (256, 512) Q4_K = 512 blocks * 144 = 73728 B.
EXTRA = [
    ("duplicate-unknown-key", False,
     dict(meta_append=[("x.custom", (mp.U32, 1)),
                       ("x.custom", (mp.U32, 2))])),
    ("duplicate-tensor-identical", False,
     dict(tensor_append=[("output_norm.weight", (256,), 0)])),
    ("partial-overlap-inside-embd", False,
     dict(offset_overrides={"blk.0.attn_q.weight": 36864})),
    ("overlap-tail-into-next", False,
     dict(offset_overrides={"output_norm.weight": 73728 - 32})),
    ("adjacent-exact-end", True,
     dict(offset_overrides={"output_norm.weight": 73728})),
]


def run(engine, path, *args, timeout=30):
    p = subprocess.run(["taskset", "-c", "3", engine, path, *args],
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/tmp/s240/engine_v18_ggufstrict")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"))
    args = ap.parse_args()
    if not os.path.isfile(args.engine):
        print(f"engine not found: {args.engine} (run build.sh)",
              file=sys.stderr)
        return 2

    mp.fix_alias_case()
    failures, flipped = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.gguf")
        cases = [(n, c, kw) for n, c, kw in mp.CASES] + \
            [(n, "extra-accept" if ok else "extra-reject", kw)
             for n, ok, kw in EXTRA]
        for name, category, kwargs in cases:
            want_accept = (category not in ("reject", "extra-reject")
                           and name not in FLIP)
            if name in FLIP:
                flipped += 1
            with open(path, "wb") as f:
                f.write(mp.build(**kwargs))
            try:
                rc, _ = run(args.engine, path, "--ids", "97",
                            "--gen", "1", timeout=10)
            except subprocess.TimeoutExpired:
                rc = None
            if (rc == 0) != want_accept or rc is None or rc < 0:
                failures.append(f"{name} rc={rc} want_accept="
                                f"{want_accept}")
    print(f"probes: {len(mp.CASES)} s236 cases ({flipped} flipped "
          f"to reject) + {len(EXTRA)} extra, "
          f"failures={len(failures)}")
    for f in failures:
        print("FAIL", f)
    assert flipped == len(FLIP), (flipped, FLIP)

    ids = ",".join(open(os.path.join(
        ROOT, "engine-v17", "ids_pp128.txt")).read().split())
    rc, out = run(args.engine, args.model, "--ids", ids,
                  "--gen", "128", timeout=300)
    gen = [ln.split()[2] for ln in out.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    print(f"real model pp128/gen128 rc={rc} gen_sha={sha} "
          f"(want 6f9867799d6f)")
    if rc != 0 or sha != "6f9867799d6f":
        failures.append("gen_sha")

    rc, out = run(args.engine, args.model, "--prompt",
                  "What is the capital of France?", "--gen", "16",
                  timeout=120)
    paris = "Paris" in out
    print(f"paris rc={rc} contains-Paris={paris}")
    if rc != 0 or not paris:
        failures.append("paris")

    print("ALL GATES PASS" if not failures else f"FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
