#!/usr/bin/env python3
"""s299 gates: optstrict-kvguard + shape policy, exact [VM t1].

1. Full s236 metadata_probes suite (106 cases) + s240's 5
   extra cases against the candidate: exactly the six
   duplicate/overlap `gap` cases flip to reject, every other
   verdict matches v17 characterization (same assertion as
   engine-v18-ggufstrict/check.py).
2. Real model pp128/gen128 at --load-threads 1/2/4, both
   --kv modes: f32 gen_sha 6f9867799d6f (bit-identical
   v17/s246), f16 4a9dee8c4031 (s149/s192/s252 numerics);
   weights line identical modulo load_threads.
3. --score Gettysburg byte-identical v17 (f32) /
   s188 kvf16 (f16).
4. Paris ids identical both modes; bad --kv rejected.
Identity gates are contention-proof; wall times are not
speed claims. Bin in /tmp/s255 (build.sh).
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get(
    "V19", "/tmp/s299/engine_v19shapepolicy")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
CPUS = {1: "3", 2: "3,1", 4: "3,1,2,0"}
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

FLIP = {"duplicate-kv-bad-second", "duplicate-arch-bad-second",
        "duplicate-tensor-bad-second", "tensor-offsets-all-zero",
        "tensor-offset-alias-embd", "duplicate-alignment-bad-second",
        # s276 opt_* wrong-type + unimplemented semantic keys
        "value-length-wrong-type", "rope-dim-wrong-type",
        "tokenizer-model-wrong-type", "tokenizer-pre-wrong-type",
        "bos-wrong-type", "eos-wrong-type", "add-bos-wrong-type",
        "alignment-wrong-type", "rope-scaling-ignored",
        "sliding-window-ignored", "add-eos-ignored",
        # s299 shape policy: quantized ne0 not multiple of 256
        "shape-h128-cols-not-256", "shape-ffn160-rows-not-64",
        "shape-d2-ne0-not-block", "shape-d6-attn-scalar"}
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

fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}",
          flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


def run_file(path, args, threads=1, timeout=1800):
    return subprocess.run(
        ["taskset", "-c", CPUS[threads], BIN, path] + args,
        capture_output=True, text=True, timeout=timeout)


def probes():
    mp.fix_alias_case()
    flipped = 0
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
                rc = run_file(path, ["--ids", "97", "--gen", "1"],
                              timeout=10).returncode
            except subprocess.TimeoutExpired:
                rc = None
            if (rc == 0) != want_accept or rc is None or rc < 0:
                fails.append(f"probe {name} rc={rc} "
                             f"want_accept={want_accept}")
    print(f"probes: {len(mp.CASES)} s236 cases ({flipped} flipped "
          f"to reject) + {len(EXTRA)} extra", flush=True)
    gate("gap cases flipped (6 s240 + 11 s276 + 4 s299)", flipped == len(FLIP), str(flipped))


def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN} (run build.sh)",
              file=sys.stderr)
        return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1 gen]",
          flush=True)
    probes()

    pp = ["--ids", IDS, "--gen", "128", "--chunk", "128"]
    want_weights = None
    for kv, want_sha, want_bytes in (
            ("f32", "6f9867799d6f", "229376"),
            ("f16", "4a9dee8c4031", "114688")):
        for t in (1, 2, 4):
            args = pp + ["--load-threads", str(t)]
            if kv == "f16" or t != 1:
                args += ["--kv", kv]  # t1/f32 = bare default
            t0 = time.time()
            r = run_file(MODEL, args, threads=t)
            gen = [ln.split()[2] for ln in r.stdout.splitlines()
                   if ln.startswith("gen ")]
            sha = hashlib.sha256(
                ",".join(gen).encode()).hexdigest()[:12]
            banner = [ln for ln in r.stdout.splitlines()
                      if "kv_bytes_token=" in ln]
            w = re.search(
                r"weights mode=(\S+) load_threads=(\d+) "
                r"q4_tensors=(\d+) q6_tensors=(\d+) fallback=(\d+) "
                r"orig_bytes=(\d+) repacked_bytes=(\d+)", r.stdout)
            print(f"[pp128gen128 kv={kv} lt={t}] rc={r.returncode} "
                  f"wall_s={time.time() - t0:.1f} gen_sha={sha} "
                  f"banner={banner}", flush=True)
            gate(f"kv={kv} lt={t} rc", r.returncode == 0)
            gate(f"kv={kv} lt={t} gen_sha", sha == want_sha, sha)
            gate(f"kv={kv} lt={t} banner",
                 banner and "v19-shapepolicy"
                 in banner[0] and f"kv={kv}" in banner[0]
                 and f"kv_bytes_token={want_bytes}" in banner[0],
                 str(banner))
            gate(f"kv={kv} lt={t} weights load_threads",
                 w is not None and w.group(2) == str(t),
                 str(w.groups() if w else None))
            if w is not None:
                rest = (w.group(1),) + w.groups()[2:]
                if want_weights is None:
                    want_weights = rest
                gate(f"kv={kv} lt={t} weights identical modulo lt",
                     rest == want_weights, f"{rest} vs {want_weights}")

    # --score byte-identical both modes (s252 gates).
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    for label, extra, ref in (
            ("f32", [], "bench-perplexity/result.txt"),
            ("f16", ["--kv", "f16"],
             "perf-kvf16-gate/ppl_kvf16.txt")):
        r = run_file(MODEL, ["--raw", "--prompt", text, "--score",
                             "--load-threads", "2"] + extra,
                     threads=2)
        mine = [ln for ln in r.stdout.splitlines()
                if ln.startswith(("score ", "ppl "))]
        theirs = [ln for ln in open(os.path.join(ROOT, ref)).read()
                  .splitlines()
                  if ln.startswith(("score ", "ppl "))]
        gate(f"score {label} byte-identical", mine == theirs,
             f"lines={len(mine)}/{len(theirs)} "
             f"{mine[-1] if mine else ''}")

    paris = ["--prompt", "What is the capital of France?",
             "--gen", "32", "--load-threads", "2"]
    gens, texts = [], []
    for extra in ([], ["--kv", "f16"]):
        r = run_file(MODEL, paris + extra, threads=2)
        gens.append([ln.split()[2] for ln in r.stdout.splitlines()
                     if ln.startswith("gen ")])
        texts.append(r.stdout.split("text_begin\n")[1]
                     .split("\ntext_end")[0]
                     if "text_begin" in r.stdout else "")
    gate("paris default", "Paris" in texts[0], repr(texts[0]))
    gate("paris f16", "Paris" in texts[1], repr(texts[1]))
    gate("paris ids identical both modes", gens[0] == gens[1],
         f"{gens[0]} vs {gens[1]}")

    r = run_file(MODEL, paris + ["--kv", "q8"], threads=2)
    gate("bad --kv rejected", r.returncode == 1
         and 'bad --kv "q8" (f32|f16)' in (r.stdout + r.stderr))

    print(f"loadavg_end={os.getloadavg()}")
    if fails:
        print("\nFAILURES:")
        for f in fails:
            print("-", f)
        return 1
    print("\nALL GATES PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
