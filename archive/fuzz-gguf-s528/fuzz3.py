#!/usr/bin/env python3
"""s528 GGUF strict fuzz expansion vs shipped engine-v19-kvauto.

Tiny synthetic GGUFs via fuzz-gguf/metadata_probes.py:build,
mutated into areas s206/s236/s237 did not cover (see README
hypotheses H1-H11). expect: accept | reject | any (any-clean:
verdict recorded, only crash/hang fails).
Usage: python3 fuzz3.py [--engine PATH] [substring-filter]
Writes results.json beside this file. Exit 1 on any failure.
"""
import argparse, json, os, random, resource, struct, subprocess
import sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
from metadata_probes import build, default_symbols, s  # noqa: E402

U32, F32, BOOL, STR, ARR = 4, 6, 7, 8, 9
EPS = "qwen3.attention.layer_norm_rms_epsilon"
BASE = build()
CASES = []  # (name, expect, bytes, gen)


def C(name, expect, data, gen=1):
    CASES.append((name, expect, data, gen))


def patch(data, off, raw):
    b = bytearray(data)
    b[off:off + len(raw)] = raw
    return bytes(b)


def parse_layout(data):
    """Return (data_start, {tensor_name: (offset, type_id)})."""
    pos = 4
    _ver, tcount, kvcount = struct.unpack_from("<IQQ", data, pos)
    pos += 20
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}

    def read_str(p):
        (n,) = struct.unpack_from("<Q", data, p)
        return data[p + 8:p + 8 + n], p + 8 + n

    def skip_value(p, tid):
        if tid in sizes:
            return p + sizes[tid]
        if tid == STR:
            return read_str(p)[1]
        if tid == ARR:
            elem, n = struct.unpack_from("<IQ", data, p)
            p += 12
            for _ in range(n):
                p = skip_value(p, elem)
            return p
        raise ValueError(tid)

    for _ in range(kvcount):
        _k, pos = read_str(pos)
        (tid,) = struct.unpack_from("<I", data, pos)
        pos = skip_value(pos + 4, tid)
    tensors = {}
    for _ in range(tcount):
        name, pos = read_str(pos)
        (ndims,) = struct.unpack_from("<I", data, pos)
        pos += 4 + 8 * ndims
        tid, off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors[name.decode()] = (off, tid)
    return (pos + 31) // 32 * 32, tensors


DATA_START, TENSORS = parse_layout(BASE)

# --- controls -------------------------------------------------------
C("base", "accept", BASE)
C("base-gen8", "accept", BASE, gen=8)

# --- H2 truncations -------------------------------------------------
n = len(BASE)
offs = [0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 15, 16, 23, 24, 25, 31,
        32, 33, 100, 500, 1000, 2000, 4000, 6000, 8000,
        DATA_START - 1, DATA_START, DATA_START + 1,
        n // 4, n // 2, 3 * n // 4, n - 1024, n - 100, n - 33, n - 32]
for off in sorted(set(offs)):
    C(f"trunc-{off}", "reject", BASE[:off])
for off in [n - 31, n - 1]:
    C(f"trunc-{off}-pad", "any", BASE[:off])

# --- H3 raw header fields -------------------------------------------
for label, off, val in [
        ("tcount-0", 8, 0), ("tcount-huge", 8, 1 << 60),
        ("tcount-plus1", 8, 14), ("kvcount-0", 16, 0),
        ("kvcount-huge", 16, 1 << 60), ("kvcount-plus1", 16, 22),
        ("keylen-huge", 24, 1 << 60), ("keylen-0", 24, 0),
        ("archlen-huge", 56, 1 << 60), ("archlen-0", 56, 0)]:
    C(label, "reject", patch(BASE, off, struct.pack("<Q", val)))
# counts swapped: 13 tensors / 21 kv in base
swapped = patch(patch(BASE, 8, struct.pack("<Q", 21)),
                16, struct.pack("<Q", 13))
C("counts-swapped", "reject", swapped)
for v in [0, 1, 4, 999, 0xFFFFFFFF]:
    C(f"version-{v}", "reject", patch(BASE, 4, struct.pack("<I", v)))
C("version-2", "accept", patch(BASE, 4, struct.pack("<I", 2)))
C("magic-lower", "reject", patch(BASE, 0, b"gguf"))
C("magic-nul", "reject", patch(BASE, 3, b"\0"))

# --- H4 metadata type sweep (unknown key) ---------------------------
payloads = {0: b"\x01", 1: b"\xff", 2: struct.pack("<H", 7),
            3: struct.pack("<h", -7), 4: struct.pack("<I", 7),
            5: struct.pack("<i", -7), 6: struct.pack("<f", 1.5),
            7: b"\x01", 8: s("x"), 10: struct.pack("<Q", 7),
            11: struct.pack("<q", -7), 12: struct.pack("<d", 1.5)}
for tid, raw in payloads.items():
    kv = s("x.s528") + struct.pack("<I", tid) + raw
    C(f"meta-type-{tid}", "accept", build(meta_append=[("x", kv)]))
for tid in [13, 14, 99]:
    kv = s("x.s528") + struct.pack("<I", tid) + b"\0" * 8
    C(f"meta-type-{tid}", "reject", build(meta_append=[("x", kv)]))
# array elem sweep: one elem of each type
for tid, raw in payloads.items():
    kv = (s("x.s528") + struct.pack("<IIQ", ARR, tid, 1) + raw)
    C(f"meta-arr-elem-{tid}", "accept", build(meta_append=[("x", kv)]))
# Pinned gap found by first s528 run: empty array's elem type is
# never validated (13/99 with count 0 accept; count 1 rejects).
for tid in [13, 99]:
    kv = s("x.s528") + struct.pack("<IIQ", ARR, tid, 0)
    C(f"meta-arr-elem-{tid}-empty", "accept",
      build(meta_append=[("x", kv)]))
    kv = s("x.s528") + struct.pack("<IIQ", ARR, tid, 1) + b"\0" * 8
    C(f"meta-arr-elem-{tid}-one", "reject",
      build(meta_append=[("x", kv)]))
kv = s("x.s528") + struct.pack("<IIQ", ARR, U32, 1 << 40)
C("meta-arr-count-huge", "reject", build(meta_append=[("x", kv)]))

# --- H4 tensor type sweeps ------------------------------------------
for tid in range(0, 21):
    want = "accept" if tid in (12, 14) else "reject"
    C(f"matvec-type-{tid}", want,
      build(tensor_replace={"blk.0.ffn_down.weight": ((256, 256), tid)},
            trailing=200_000))
for tid in range(0, 21):
    want = "accept" if tid == 0 else "reject"
    C(f"norm-type-{tid}", want,
      build(tensor_replace={"output_norm.weight": ((256,), tid)}))

# --- ndims / dim edges ----------------------------------------------
for label, dims in [("ndims0", ()), ("ndims2-256x1", (256, 1)),
                    ("ndims3", (256, 1, 1)), ("ndims4", (256, 1, 1, 1)),
                    ("dim0", (0,)), ("dim-huge", (1 << 40,))]:
    C(f"norm-{label}", "reject",
      build(tensor_replace={"output_norm.weight": (dims, 0)}))
C("matvec-ndims1", "reject",
  build(tensor_replace={"blk.0.attn_q.weight": ((65536,), 12)}))
C("matvec-dim0", "reject",
  build(tensor_replace={"blk.0.attn_q.weight": ((256, 0), 12)}))

# --- H5 duplicate / overlap geometry --------------------------------
C("dup-kv-identical", "reject",
  build(meta_append=[(EPS, (F32, 1e-6))]))
C("dup-kv-diff-type", "reject", build(meta_append=[(EPS, (U32, 1))]))
C("triplicate-unknown-kv", "reject",
  build(meta_append=[("x.a", (U32, 1)), ("x.a", (U32, 2)),
                     ("x.a", (U32, 3))]))
C("dup-unknown-tensor", "reject",
  build(tensor_append=[("x.weight", (256,), 0),
                       ("x.weight", (256,), 0)]))
embd_end = TENSORS["output_norm.weight"][0]  # embd is first, size=off
C("overlap-tail-32", "reject",
  build(offset_overrides={"output_norm.weight": embd_end - 32}))
C("overlap-contained", "reject",
  build(offset_overrides={"blk.0.attn_q.weight": 36864}))
C("overlap-exact-alias-norm", "reject",
  build(offset_overrides={"blk.0.attn_norm.weight": embd_end}))
C("adjacent-gap-32", "accept", build(offset_gap=32))

# --- H6 alignment with real layout ----------------------------------
for a in [2, 8, 16, 64, 128, 512, 2048]:
    C(f"alignment-{a}", "accept",
      build(meta_replace={"general.alignment": (U32, a)}))

# --- H7 tokenizer edges ---------------------------------------------
syms = default_symbols()
kinds = [1] * 257 + [3, 3, 4, 4, 3]
C("token-empty", "any", build(symbols=syms[:10] + [""] + syms[11:],
                              kinds=kinds))
C("token-dup-byte", "reject",
  build(symbols=syms + [syms[0]], kinds=kinds + [1]))
for label, merges in [("empty", [""]), ("nospace", ["ab"]),
                      ("three-fields", ["a b c"]),
                      ("lead-space", [" a b"]),
                      ("trail-space", ["a b "]),
                      ("self", ["a a"]), ("special", ["<|im_end|> a"])]:
    C(f"merge-{label}", "any", build(merges=merges))
for v in [0, 2, 5, 6, 255]:
    C(f"token-type-{v}", "any", build(kinds=[v] + kinds[1:]))
for key in ["bos", "eos"]:
    for v in [261, 262, 511]:
        C(f"{key}-{v}", "any", build(meta_replace={
            f"tokenizer.ggml.{key}_token_id": (U32, v)}))
C("add-bos-no-bos", "any", build(
    meta_remove={"tokenizer.ggml.bos_token_id"},
    meta_replace={"tokenizer.ggml.add_bos_token": (BOOL, 1)}))
C("add-bos-1", "accept", build(
    meta_replace={"tokenizer.ggml.add_bos_token": (BOOL, 1)}))
C("symbols-100", "any", build(symbols=syms[:100], kinds=kinds[:100]))

# --- H8 corrupt tensor data -----------------------------------------
def data_patch(name, tensor, raw, gen=8):
    off = DATA_START + TENSORS[tensor][0]
    C(name, "any", patch(BASE, off, raw), gen=gen)

data_patch("data-norm-nan", "output_norm.weight",
           struct.pack("<f", float("nan")) * 256)
data_patch("data-norm-inf", "blk.0.attn_norm.weight",
           struct.pack("<f", float("inf")) * 256)
data_patch("data-norm-huge", "output_norm.weight",
           struct.pack("<f", 1e38) * 256)
data_patch("data-q4k-d-nan", "token_embd.weight",
           struct.pack("<HH", 0x7E00, 0x7C00))  # d=NaN, dmin=Inf f16
data_patch("data-ffn-ff", "blk.0.ffn_down.weight", b"\xff" * 36864)
C("data-all-ff", "any",
  BASE[:DATA_START] + b"\xff" * (len(BASE) - DATA_START), gen=8)
rng = random.Random(528)
C("data-all-random", "any",
  BASE[:DATA_START] + bytes(rng.randrange(256)
                            for _ in range(len(BASE) - DATA_START)),
  gen=8)
q6 = build(tensor_replace={"blk.0.ffn_down.weight": ((256, 256), 14)},
           trailing=200_000)
q6_start, q6_tensors = parse_layout(q6)
q6_off = q6_start + q6_tensors["blk.0.ffn_down.weight"][0]
C("data-q6k-d-nan", "any",
  patch(q6, q6_off + 208, struct.pack("<H", 0x7E00)), gen=8)

# --- H9 context ------------------------------------------------------
C("context-huge-gen32", "accept",
  build(config=dict(context=0xFFFFFFFF)), gen=32)
C("context-2-gen4", "any", build(config=dict(context=2)), gen=4)
C("context-1-gen1", "any", build(config=dict(context=1)), gen=1)

# --- H10 shape-policy boundaries ------------------------------------
C("shape-h512", "accept", build(config=dict(h=512)))
C("shape-h384", "reject", build(config=dict(h=384)))
C("shape-ffn384", "reject", build(config=dict(ffn=384)))
C("shape-nq4-d64", "accept", build(config=dict(nq=4, d=64)))
C("shape-nq2-d64", "reject", build(config=dict(nq=2, d=64)))
C("shape-vocab768", "accept", build(config=dict(vocab=768)))
C("shape-layers0", "reject", build(config=dict(layers=0)))
C("shape-layers3", "accept", build(config=dict(layers=3)))

# --- H11 seeded multi-byte header mutations -------------------------
rng = random.Random(20261228)
for i in range(120):
    b = bytearray(BASE)
    for _ in range(rng.randint(1, 8)):
        pos = rng.randrange(0, 8192)
        b[pos] ^= rng.randint(1, 255)
    C(f"mut-{i:03d}", "any", bytes(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.environ.get(
        "ENGINE", "/tmp/s528/engine"))
    ap.add_argument("filter", nargs="?", default="")
    args = ap.parse_args()
    if not os.path.isfile(args.engine):
        print(f"engine not found: {args.engine}", file=sys.stderr)
        return 2

    def limit():
        resource.setrlimit(resource.RLIMIT_AS,
                           (2 << 30, 2 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))

    cases = [c for c in CASES if args.filter in c[0]]
    results, failures = [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.gguf")
        for name, expect, data, gen in cases:
            with open(path, "wb") as f:
                f.write(data)
            t0 = time.time()
            try:
                p = subprocess.run(
                    [args.engine, path, "--ids", "97",
                     "--gen", str(gen)],
                    capture_output=True, text=True, timeout=15,
                    preexec_fn=limit)
                rc, out = p.returncode, p.stdout + p.stderr
            except subprocess.TimeoutExpired:
                rc, out = None, "timeout"
            wall = round(time.time() - t0, 2)
            if rc is None:
                verdict = "hang"
            elif rc < 0:
                verdict = "crash"
            elif rc == 0:
                verdict = "accepted"
            else:
                verdict = "clean_reject"
            ok = (verdict in ("accepted", "clean_reject")
                  and (expect == "any"
                       or (expect == "accept") == (verdict == "accepted")))
            tail = [ln for ln in out.splitlines() if ln.strip()]
            results.append(dict(name=name, expect=expect,
                                verdict=verdict, rc=rc, wall=wall,
                                ok=ok,
                                tail=tail[-1][:140] if tail else ""))
            if not ok:
                failures.append(name)
                print(f"FAIL {name:28s} expect={expect} "
                      f"verdict={verdict} rc={rc} "
                      f"{results[-1]['tail']}")
    from collections import Counter
    print("verdicts:", dict(Counter(r["verdict"] for r in results)),
          f"total={len(results)} failures={len(failures)}")
    muts = [r for r in results if r["name"].startswith("mut-")]
    if muts:
        print("mutations:", dict(Counter(r["verdict"] for r in muts)))
    print("max child RSS MiB:",
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
