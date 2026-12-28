#!/usr/bin/env python3
"""s519 arch synthetic expand for engine-v19-kvauto [VM t1].

Beyond s449 (zero-weight, all-Q4_K, 1-token prompt): shape
extremes multi-token, nonzero patterned weights with
theta/eps sensitivity, per-tensor Q6_K placement, semantic
rejects + exact context boundary, load-thread invariance.
Own GGUF builder: deterministic patterned Q4_K (144B/block)
and Q6_K (210B/block) weights, F32 norms near 1.0.
Engine: $ENGINE or /tmp/s519/engine_v19kvauto, taskset -c 3.
"""
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

BIN = os.environ.get("ENGINE", "/tmp/s519/engine_v19kvauto")
U32, F32, BOOL, STR, ARR = mp.U32, mp.F32, mp.BOOL, mp.STR, mp.ARR
EPS = "qwen3.attention.layer_norm_rms_epsilon"
THETA = "qwen3.rope.freq_base"
IDS = "97,98,99,100,101,102,103,104"


def lcg_bytes(seed, n):
    x = seed & 0xFFFFFFFF
    out = bytearray()
    while len(out) < n:
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out += struct.pack("<I", x)
    return bytes(out[:n])


def tensor_bytes(name, dims, tid, patterned):
    elems = 1
    for dim in dims:
        elems *= dim
    if tid == 0:
        if not patterned:
            return bytes(elems * 4)
        return b"".join(struct.pack("<f", 1.0 + 0.01 * ((i % 7) - 3))
                        for i in range(elems))
    assert elems % 256 == 0, (name, dims)
    blocks = elems // 256
    if not patterned:
        return bytes(blocks * (144 if tid == 12 else 210))
    seed = zlib.crc32(name.encode())
    out = bytearray()
    for b in range(blocks):
        raw = lcg_bytes(seed + 7919 * b, 220)
        if tid == 12:  # Q4_K: d, dmin, scales[12], qs[128]
            out += struct.pack("<ee", 0.0008 * (1 + (b % 5) * 0.3),
                               0.0002 * (b % 3))
            out += bytes(4 + v % 20 for v in raw[:12]) + raw[12:140]
        else:  # Q6_K: ql[128], qh[64], scales[16] i8, d
            out += raw[:128] + raw[128:192]
            out += bytes(((v % 5) - 2) & 0xFF for v in raw[192:208])
            out += struct.pack("<e", 0.001 * (1 + (b % 4) * 0.25))
    return bytes(out)


def build(config=None, meta_replace=None, meta_append=(),
          patterned=False, q6=lambda name: False, untied=False):
    cfg = dict(context=16, h=256, layers=1, ffn=256, nq=2, nkv=1,
               d=128, vocab=512)
    cfg.update(config or {})
    symbols = mp.default_symbols()
    kinds = [1] * 257 + [3, 3, 4, 4, 3]
    meta = [
        ("general.architecture", (STR, "qwen3")),
        ("general.alignment", (U32, 32)),
        ("qwen3.context_length", (U32, cfg["context"])),
        ("qwen3.embedding_length", (U32, cfg["h"])),
        ("qwen3.block_count", (U32, cfg["layers"])),
        ("qwen3.feed_forward_length", (U32, cfg["ffn"])),
        ("qwen3.attention.head_count", (U32, cfg["nq"])),
        ("qwen3.attention.head_count_kv", (U32, cfg["nkv"])),
        ("qwen3.attention.key_length", (U32, cfg["d"])),
        ("qwen3.attention.value_length", (U32, cfg["d"])),
        ("qwen3.rope.dimension_count", (U32, cfg["d"])),
        (EPS, (F32, 1e-6)),
        (THETA, (F32, 1000000.0)),
        ("tokenizer.ggml.model", (STR, "gpt2")),
        ("tokenizer.ggml.pre", (STR, "qwen2")),
        ("tokenizer.ggml.tokens", (ARR, (STR, symbols))),
        ("tokenizer.ggml.token_type", (ARR, (U32, kinds))),
        ("tokenizer.ggml.merges", (ARR, (STR, ["a b"]))),
        ("tokenizer.ggml.bos_token_id", (U32, 261)),
        ("tokenizer.ggml.eos_token_id", (U32, 258)),
        ("tokenizer.ggml.add_bos_token", (BOOL, 0)),
    ]
    replace = meta_replace or {}
    meta = [(k, replace.get(k, v)) for k, v in meta]
    meta += list(meta_append)

    h, ffn, d = cfg["h"], cfg["ffn"], cfg["d"]
    q_out, kv_out = cfg["nq"] * d, cfg["nkv"] * d

    def mat(name, dims):
        return (name, dims, 14 if q6(name) else 12)

    spec = [mat("token_embd.weight", (h, cfg["vocab"])),
            ("output_norm.weight", (h,), 0)]
    if untied:
        spec.append(mat("output.weight", (h, cfg["vocab"])))
    for layer in range(cfg["layers"]):
        p = f"blk.{layer}."
        spec += [
            (p + "attn_norm.weight", (h,), 0),
            mat(p + "attn_q.weight", (h, q_out)),
            mat(p + "attn_k.weight", (h, kv_out)),
            mat(p + "attn_v.weight", (h, kv_out)),
            (p + "attn_q_norm.weight", (d,), 0),
            (p + "attn_k_norm.weight", (d,), 0),
            mat(p + "attn_output.weight", (q_out, h)),
            (p + "ffn_norm.weight", (h,), 0),
            mat(p + "ffn_gate.weight", (h, ffn)),
            mat(p + "ffn_up.weight", (h, ffn)),
            mat(p + "ffn_down.weight", (ffn, h)),
        ]
    infos, offset, blobs = b"", 0, []
    for name, dims, tid in spec:
        blob = tensor_bytes(name, dims, tid, patterned)
        infos += (mp.s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", dim) for dim in dims)
                  + struct.pack("<IQ", tid, offset))
        pad = (-len(blob)) % 32
        blobs.append(blob + bytes(pad))
        offset += len(blob) + pad
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta))
              + b"".join(mp.kv_entry(k, v) for k, v in meta) + infos)
    return header + bytes((-len(header)) % 32) + b"".join(blobs)


FAILS = []
TMP = None


def run(name, data, gen=4, extra=(), ids=IDS):
    path = os.path.join(TMP, "probe.gguf")
    with open(path, "wb") as f:
        f.write(data)
    try:
        p = subprocess.run(["taskset", "-c", "3", BIN, path,
                            "--ids", ids, "--gen", str(gen), "--debug", *extra],
                           capture_output=True, text=True, timeout=120)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        rc, out = None, "timeout"
    cfg = [ln for ln in out.splitlines() if ln.startswith("config ")]
    err = [ln for ln in out.splitlines() if ln.startswith("error:")]
    gen_ids = [int(m.group(1)) for m in
               re.finditer(r"^gen \d+ (\d+)$", out, re.M)]
    m = re.search(r"^checksum (-?[\d.]+)$", out, re.M)
    cksum = float(m.group(1)) if m else None
    m = re.search(r"q4_tensors=(\d+) q6_tensors=(\d+) fallback=(\d+)", out)
    counts = (int(m.group(1)), int(m.group(2))) if m else None
    fb = int(m.group(3)) if m else None
    print(f"  {name:34s} rc={rc} gen={gen_ids} cksum={cksum} "
          f"q4/q6={counts} fb={fb} {(cfg or err or [''])[0][:95]}",
          flush=True)
    return dict(rc=rc, out=out, cfg=cfg[0] if cfg else "",
                err=err[0] if err else "", gen=gen_ids,
                cksum=cksum, counts=counts)


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)
    if not cond:
        FAILS.append(name)


def finite_nonzero(r):
    return (r["rc"] == 0 and r["cksum"] is not None
            and math.isfinite(r["cksum"]) and r["cksum"] != 0.0)


def main():
    global TMP
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN}", file=sys.stderr)
        return 2
    print(f"loadavg={os.getloadavg()} [VM t1] bin={BIN}")
    with tempfile.TemporaryDirectory() as tmp:
        TMP = tmp
        # H1 shape extremes, zero weights, multi-token prompt
        h1 = [
            ("group3-nq6nkv2d128", dict(nq=6, nkv=2), 4, "NQ=6 NKV=2 D=128"),
            ("group16-nq16nkv1d32", dict(nq=16, nkv=1, d=32), 4, "NQ=16 NKV=1 D=32"),
            ("mha-nq=nkv8d64", dict(nq=8, nkv=8, d=64), 4, "NQ=8 NKV=8 D=64"),
            ("d16-nq16", dict(nq=16, nkv=4, d=16), 4, "NQ=16 NKV=4 D=16"),
            ("d512-nq2", dict(nq=2, nkv=1, d=512), 4, "NQ=2 NKV=1 D=512"),
            ("L8-tiny", dict(layers=8), 4, "H=256 L=8"),
            ("h768-ffn1536-nq4", dict(h=768, ffn=1536, nq=4, nkv=2), 4,
             "H=768 L=1 NQ=4 NKV=2 D=128 I=1536"),
            ("w0.6B-L1", dict(h=1024, ffn=3072, nq=16, nkv=8), 4,
             "H=1024 L=1 NQ=16 NKV=8 D=128 I=3072"),
            ("w1.7B-L1", dict(h=2048, ffn=6144, nq=16, nkv=8), 2,
             "H=2048 L=1 NQ=16 NKV=8 D=128 I=6144"),
            ("vocab65536", dict(vocab=65536), 4, "V=65536"),
        ]
        for name, cfg, gen, needle in h1:
            r = run(name, build(config=cfg), gen=gen)
            check(f"H1 {name}", r["rc"] == 0 and needle in r["cfg"]
                  and len(r["gen"]) == gen and r["cksum"] is not None
                  and math.isfinite(r["cksum"]))

        # H2 nonzero patterned weights + theta/eps sensitivity
        h2 = [
            ("base-group2d128", {}),
            ("group4-d64", dict(nq=8, nkv=2, d=64)),
            ("group3-d128", dict(nq=6, nkv=2)),
            ("d96-nq8", dict(nq=8, nkv=2, d=96)),
        ]
        for name, cfg in h2:
            zero = run(f"{name}-zero", build(config=cfg))
            nz = run(f"{name}-patterned",
                     build(config=cfg, patterned=True))
            rep = run(f"{name}-repeat",
                      build(config=cfg, patterned=True))
            th = run(f"{name}-theta1e4",
                     build(config=cfg, patterned=True,
                           meta_replace={THETA: (F32, 10000.0)}))
            ep = run(f"{name}-eps1e-3",
                     build(config=cfg, patterned=True,
                           meta_replace={EPS: (F32, 1e-3)}))
            check(f"H2 {name} nonzero!=zero",
                  finite_nonzero(nz) and nz["cksum"] != zero["cksum"],
                  f"nz={nz['cksum']} zero={zero['cksum']}")
            check(f"H2 {name} repeat-identical",
                  rep["gen"] == nz["gen"] and rep["cksum"] == nz["cksum"])
            check(f"H2 {name} theta-sensitive",
                  finite_nonzero(th) and th["cksum"] != nz["cksum"],
                  f"theta={th['cksum']}")
            check(f"H2 {name} eps-sensitive",
                  finite_nonzero(ep) and ep["cksum"] != nz["cksum"],
                  f"eps={ep['cksum']}")

        # H3 Q6_K placement
        h3 = [
            ("all-q6", dict(q6=lambda n: True), (0, 8)),
            ("embd-q6", dict(q6=lambda n: n == "token_embd.weight"),
             (7, 1)),
            ("down-q6",
             dict(q6=lambda n: n.endswith("ffn_down.weight")), (7, 1)),
            ("untied-output-q6",
             dict(q6=lambda n: n == "output.weight", untied=True),
             (8, 1)),
        ]
        for name, kw, counts in h3:
            r = run(name, build(patterned=True, **kw))
            rep = run(f"{name}-repeat", build(patterned=True, **kw))
            check(f"H3 {name}", finite_nonzero(r)
                  and r["counts"] == counts
                  and rep["gen"] == r["gen"]
                  and rep["cksum"] == r["cksum"],
                  f"counts={r['counts']} want={counts}")

        # H4 semantic rejects + context boundary
        h4 = [
            ("partial-rope-dim64",
             dict(meta_replace={"qwen3.rope.dimension_count": (U32, 64)}),
             "partial RoPE"),
            ("rope-scaling-factor",
             dict(meta_append=[("qwen3.rope.scaling.factor",
                                (F32, 2.0))]), "error:"),
            ("sliding-window",
             dict(meta_append=[("qwen3.attention.sliding_window",
                                (U32, 128))]), "error:"),
            ("add-eos",
             dict(meta_append=[("tokenizer.ggml.add_eos_token",
                                (BOOL, 1))]), "error:"),
            ("nkv-zero",
             dict(meta_replace={"qwen3.attention.head_count_kv":
                                (U32, 0)}), "head_count_kv"),
            ("layers-zero",
             dict(meta_replace={"qwen3.block_count": (U32, 0)}),
             "block_count"),
            ("d-zero",
             dict(meta_replace={"qwen3.attention.key_length":
                                (U32, 0)}), "key_length"),
            ("context11-cap12", dict(config=dict(context=11)),
             "context_length"),
        ]
        for name, kw, needle in h4:
            r = run(name, build(**kw))
            check(f"H4 {name}", r["rc"] == 1 and needle in r["out"],
                  r["err"][:90])
        r = run("context12-cap12", build(config=dict(context=12)))
        check("H4 context12-cap12 runs", r["rc"] == 0
              and len(r["gen"]) == 4)

        # H5 load-thread invariance, variant shape nonzero
        cfg = dict(h=768, ffn=1536, nq=4, nkv=2)
        a = run("h768-load1", build(config=cfg, patterned=True),
                extra=("--load-threads", "1"))
        b = run("h768-load4", build(config=cfg, patterned=True),
                extra=("--load-threads", "4"))
        check("H5 load-threads 1==4", finite_nonzero(a)
              and a["gen"] == b["gen"] and a["cksum"] == b["cksum"],
              f"{a['cksum']} vs {b['cksum']}")

    print(f"failures={len(FAILS)} {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
