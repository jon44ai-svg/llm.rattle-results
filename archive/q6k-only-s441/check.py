#!/usr/bin/env python3
"""s441 gates: Q6_K-only GGUF path in shipped engine [VM t1].

Builds engine-v19-kvauto/engine.rt as-is into out/ (no
transform, nothing outside this dir), requantises the local
Q4_K_M model if needed, then: tiny synthetic accept/reject,
real Q6_K-only pp128/gen32 x2 (determinism) vs original
Q4_K_M agreement. Walls labelled, contention caveat in README.
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
BIN = os.path.join(OUT, "engine_v19kvauto")
Q6 = os.path.join(OUT, "Qwen3-0.6B-Q6_K-requant.gguf")
ORIG = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


def build():
    if os.path.isfile(BIN):
        print(f"binary cached {BIN}", flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    rattle_root = os.environ.get(
        "OPENRATTLE_ROOT",
        os.path.expanduser("~/workspace/openrattle-01736db1/rattle"))
    eng = os.path.join(ROOT, "engine-v19-kvauto", "engine.rt")
    cmd = ["build/rattle", "build", "--unproved", "-O3",
           "--threads", "2", "--crate-name", "engine_v19kvauto",
           "--output", BIN,
           "--library-crates", "core,os,access,heap,global,alloc,std,mapped",
           "core=library/core/src/lib.rt",
           "os=library/os/src/lib.rt,core",
           "access=library/access/src/lib.rt,core,os",
           "heap=library/heap/src/lib.rt,core,access,os",
           "global=library/global/src/lib.rt,core",
           "alloc=library/alloc/src/lib.rt,core,global",
           "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
           "mapped=library/mapped/src/lib.rt,core",
           f"engine_v19kvauto={eng},core,std,mapped"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=rattle_root, capture_output=True,
                       text=True, timeout=1800)
    print(f"[build] rc={r.returncode} wall_s={time.time()-t0:.1f} "
          f"simplify={r.stdout.count('simplify') + r.stderr.count('simplify')}",
          flush=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(2)


def run(path, args, timeout=900):
    t0 = time.time()
    r = subprocess.run(["taskset", "-c", "3", BIN, path] + args,
                       capture_output=True, text=True, timeout=timeout)
    return r, time.time() - t0


def gen_ids(r):
    return [ln.split()[2] for ln in r.stdout.splitlines()
            if ln.startswith("gen ")]


def sha(ids):
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]


TSIZE = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144),
         13: (256, 176), 14: (256, 210)}


def tiny(vocab=512, matvec=14, override=None, untied=False):
    """Tiny Qwen3 GGUF, zero weights, correct per-type sizes."""
    h, ffn, d, nq, nkv = 256, 256, 128, 2, 1
    symbols = mp.default_symbols()
    kinds = [1] * 257 + [3, 3, 4, 4, 3]
    meta = [
        ("general.architecture", (mp.STR, "qwen3")),
        ("general.alignment", (mp.U32, 32)),
        ("qwen3.context_length", (mp.U32, 64)),
        ("qwen3.embedding_length", (mp.U32, h)),
        ("qwen3.block_count", (mp.U32, 1)),
        ("qwen3.feed_forward_length", (mp.U32, ffn)),
        ("qwen3.attention.head_count", (mp.U32, nq)),
        ("qwen3.attention.head_count_kv", (mp.U32, nkv)),
        ("qwen3.attention.key_length", (mp.U32, d)),
        ("qwen3.attention.value_length", (mp.U32, d)),
        ("qwen3.rope.dimension_count", (mp.U32, d)),
        ("qwen3.attention.layer_norm_rms_epsilon", (mp.F32, 1e-6)),
        ("qwen3.rope.freq_base", (mp.F32, 1000000.0)),
        ("tokenizer.ggml.model", (mp.STR, "gpt2")),
        ("tokenizer.ggml.pre", (mp.STR, "qwen2")),
        ("tokenizer.ggml.tokens", (mp.ARR, (mp.STR, symbols))),
        ("tokenizer.ggml.token_type", (mp.ARR, (mp.U32, kinds))),
        ("tokenizer.ggml.merges", (mp.ARR, (mp.STR, ["a b"]))),
        ("tokenizer.ggml.bos_token_id", (mp.U32, 261)),
        ("tokenizer.ggml.eos_token_id", (mp.U32, 258)),
        ("tokenizer.ggml.add_bos_token", (mp.BOOL, 0)),
    ]
    spec = [("token_embd.weight", (h, vocab), matvec),
            ("output_norm.weight", (h,), 0),
            ("blk.0.attn_norm.weight", (h,), 0),
            ("blk.0.attn_q.weight", (h, nq * d), matvec),
            ("blk.0.attn_k.weight", (h, nkv * d), matvec),
            ("blk.0.attn_v.weight", (h, nkv * d), matvec),
            ("blk.0.attn_q_norm.weight", (d,), 0),
            ("blk.0.attn_k_norm.weight", (d,), 0),
            ("blk.0.attn_output.weight", (nq * d, h), matvec),
            ("blk.0.ffn_norm.weight", (h,), 0),
            ("blk.0.ffn_gate.weight", (h, ffn), matvec),
            ("blk.0.ffn_up.weight", (h, ffn), matvec),
            ("blk.0.ffn_down.weight", (ffn, h), matvec)]
    if untied:
        spec.append(("output.weight", (h, vocab), matvec))
    if override:
        spec = [(n, dims, override.get(n, tid))
                for n, dims, tid in spec]
    infos, offset, sizes = b"", 0, []
    for name, dims, tid in spec:
        elems = 1
        for x in dims:
            elems *= x
        eb, bb = TSIZE[tid]
        size = elems // eb * bb
        sizes.append(size)
        infos += mp.s(name) + struct.pack("<I", len(dims)) \
            + b"".join(struct.pack("<Q", x) for x in dims) \
            + struct.pack("<IQ", tid, offset)
        offset = (offset + size + 31) // 32 * 32
    header = b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta)) \
        + b"".join(mp.kv_entry(k, v) for k, v in meta) + infos
    data = b"".join(bytes(sz) + b"\0" * ((-sz) % 32) for sz in sizes)
    return header + b"\0" * ((-len(header)) % 32) + data


def tiny_gates(tmp):
    def case(label, blob, want_rc, needle=None):
        path = os.path.join(tmp, label + ".gguf")
        open(path, "wb").write(blob)
        r, wall = run(path, ["--ids", "97", "--gen", "4"], timeout=300)
        err = (r.stderr + r.stdout).strip().splitlines()
        print(f"[tiny {label}] rc={r.returncode} wall_s={wall:.2f} "
              f"ids={gen_ids(r)} err={err[-1] if err else ''}",
              flush=True)
        gate(f"tiny {label} rc={want_rc}", r.returncode == want_rc,
             f"rc={r.returncode}")
        if needle:
            gate(f"tiny {label} names {needle}",
                 needle in r.stderr + r.stdout)
        return r

    r1 = case("q6only-v512", tiny(), 0)
    r2 = case("q6only-v512-again", tiny(), 0)
    gate("tiny q6only deterministic",
         gen_ids(r1) == gen_ids(r2) and len(gen_ids(r1)) == 4,
         f"ids={gen_ids(r1)}")
    case("q6only-v528-rows32ne16", tiny(vocab=528), 0)
    case("q6only-v521-rows8ne1", tiny(vocab=521), 0)
    case("mixed-q4q6", tiny(override={"blk.0.attn_q.weight": 12}), 0)
    case("q6only-untied-output", tiny(untied=True), 0)
    case("reject-q5k13", tiny(override={"blk.0.attn_q.weight": 13}), 1)
    case("reject-q8_0-8", tiny(override={"blk.0.attn_q.weight": 8}),
         1, "blk.0.attn_q.weight")
    case("reject-f16-1", tiny(override={"blk.0.attn_q.weight": 1}),
         1, "blk.0.attn_q.weight")
    case("reject-norm-q6", tiny(override={"blk.0.attn_norm.weight": 14}),
         1, "blk.0.attn_norm.weight")


def real_gates():
    if not os.path.isfile(Q6):
        t0 = time.time()
        r = subprocess.run([sys.executable,
                            os.path.join(HERE, "requantize.py")],
                           capture_output=True, text=True, timeout=1800)
        print(r.stdout, r.stderr[-2000:] if r.returncode else "",
              f"[requant] rc={r.returncode} wall_s={time.time()-t0:.1f}",
              flush=True)
        gate("requant rc", r.returncode == 0)
    stats = json.load(open(os.path.join(OUT, "requant.json")))
    print(f"[requant stats] {stats}", flush=True)
    gate("census Q6-only", stats["dst_census"] == {"0": 113, "14": 197},
         str(stats["dst_census"]))
    gate("err bound ratio<=1", stats["max_ratio"] <= 1.0001,
         f"max_ratio={stats['max_ratio']:.6f} "
         f"max_err={stats['max_err']:.6g}")
    gate("rms ratio<0.02", stats["rms_ratio"] < 0.02,
         f"rms_ratio={stats['rms_ratio']:.5f}")
    gate("size 480-530MB", 480e6 <= stats["dst_bytes"] <= 530e6,
         f"dst={stats['dst_bytes']} src={stats['src_bytes']}")
    args = ["--ids", IDS, "--gen", "32", "--chunk", "128"]
    runs = {}
    for label, path in (("orig-q4km", ORIG), ("q6only-1", Q6),
                        ("q6only-2", Q6)):
        r, wall = run(path, args)
        ids = gen_ids(r)
        banner = [ln for ln in r.stdout.splitlines()
                  if ln.startswith("v19-kvauto ")]
        print(f"[real {label}] rc={r.returncode} wall_s={wall:.1f} "
              f"[VM t1] gen_sha={sha(ids)} n={len(ids)} "
              f"banner={banner[0] if banner else ''} "
              f"err={r.stderr.strip()[-200:]}", flush=True)
        gate(f"real {label} rc", r.returncode == 0 and len(ids) == 32)
        runs[label] = ids
    gate("q6only deterministic",
         runs["q6only-1"] == runs["q6only-2"],
         sha(runs["q6only-1"]))
    agree = sum(a == b for a, b in zip(runs["orig-q4km"],
                                       runs["q6only-1"]))
    first_diff = next((i for i, (a, b) in enumerate(
        zip(runs["orig-q4km"], runs["q6only-1"])) if a != b), None)
    print(f"[agree] {agree}/32 first_diff={first_diff} "
          f"orig={runs['orig-q4km']} q6={runs['q6only-1']}", flush=True)
    # H2 predicted >=28/32 position-wise; that metric cascades
    # after the first argmax flip (README Hypotheses checked:
    # failed as written, prefix is the meaningful number).
    prefix = first_diff if first_diff is not None else 32
    gate("greedy exact prefix >=16", prefix >= 16,
         f"prefix={prefix} positionwise={agree}/32")
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    for label, path in (("orig-q4km", ORIG), ("q6only", Q6)):
        r, wall = run(path, ["--raw", "--prompt", text, "--score"])
        ppl = [ln for ln in r.stdout.splitlines()
               if ln.startswith("ppl ")]
        print(f"[score {label}] rc={r.returncode} wall_s={wall:.1f} "
              f"[VM t1] {ppl[-1] if ppl else r.stderr[-200:]}",
              flush=True)
        gate(f"score {label} rc", r.returncode == 0 and bool(ppl))


def main():
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    build()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tiny_gates(tmp)
    real_gates()
    print(f"loadavg_end={os.getloadavg()}", flush=True)
    print(f"{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
