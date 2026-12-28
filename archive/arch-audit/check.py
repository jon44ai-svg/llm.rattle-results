#!/usr/bin/env python3
"""s449 synthetic non-0.6B header gate for engine-v19-kvauto.

Coherent config changes (metadata+tensors agree) must run;
metadata-only incoherent mutations and shape-policy shapes
must clean-reject (rc=1, named error, no signal/timeout).
Zero-weight GGUFs via fuzz-gguf/metadata_probes.build.
Engine: $ENGINE or /tmp/s449/engine_v19kvauto, taskset -c 3.
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

BIN = os.environ.get("ENGINE", "/tmp/s449/engine_v19kvauto")
U32, F32, STR = mp.U32, mp.F32, mp.STR
EPS = "qwen3.attention.layer_norm_rms_epsilon"
THETA = "qwen3.rope.freq_base"

# (name, expect, build_kwargs, gen, config_substr_or_err_substr)
CASES = [
    # H1 coherent non-0.6B shapes: run, config echoes metadata
    ("base-tiny", "run", {}, 2, "H=256 L=1 NQ=2 NKV=1 D=128 I=256 V=512"),
    ("h512-L2-ffn768", "run", dict(config=dict(h=512, layers=2, ffn=768)),
     2, "H=512 L=2 NQ=2 NKV=1 D=128 I=768"),
    ("group1-nq=nkv", "run", dict(config=dict(nq=2, nkv=2)), 2, "NQ=2 NKV=2"),
    ("group4-d64", "run", dict(config=dict(nq=8, nkv=2, d=64)),
     2, "NQ=8 NKV=2 D=64"),
    ("group8-d32", "run", dict(config=dict(nq=8, nkv=1, d=32)),
     2, "NQ=8 NKV=1 D=32"),
    ("d64-nq4", "run", dict(config=dict(nq=4, nkv=2, d=64)), 2, "D=64"),
    ("d96-nq8", "run", dict(config=dict(nq=8, nkv=2, d=96)), 2, "D=96"),
    ("d256-nq2", "run", dict(config=dict(nq=2, nkv=1, d=256)), 2, "D=256"),
    ("ffn512-L4", "run", dict(config=dict(ffn=512, layers=4)), 2, "L=4"),
    ("untied-output", "run",
     dict(tensor_append=[("output.weight", (256, 512), 12)]), 2, "tied=false"),
    # H4 odd-but-valid
    ("vocab1000", "run", dict(config=dict(vocab=1000)), 2, "V=1000"),
    ("vocab262", "run", dict(config=dict(vocab=262)), 2, "V=262"),
    ("eps1e-5-theta1e4", "run",
     dict(meta_replace={EPS: (F32, 1e-5), THETA: (F32, 10000.0)}), 2, "H=256"),
    ("cap>context", "reject", dict(config=dict(context=4)), 8, "context_length"),
    # H2 metadata-only incoherent mutations: clean reject
    ("meta-h512", "reject",
     dict(meta_replace={"qwen3.embedding_length": (U32, 512)}), 2, "error:"),
    ("meta-L2", "reject",
     dict(meta_replace={"qwen3.block_count": (U32, 2)}), 2, "error:"),
    ("meta-ffn512", "reject",
     dict(meta_replace={"qwen3.feed_forward_length": (U32, 512)}), 2, "error:"),
    ("meta-nq4", "reject",
     dict(meta_replace={"qwen3.attention.head_count": (U32, 4)}), 2, "error:"),
    ("meta-nkv2", "reject",
     dict(meta_replace={"qwen3.attention.head_count_kv": (U32, 2)}), 2, "error:"),
    ("meta-d64", "reject",
     dict(meta_replace={"qwen3.attention.key_length": (U32, 64),
                        "qwen3.attention.value_length": (U32, 64),
                        "qwen3.rope.dimension_count": (U32, 64)}), 2, "error:"),
    ("meta-arch-qwen3moe", "reject",
     dict(meta_replace={"general.architecture": (STR, "qwen3moe")}), 2,
     "general.architecture"),
    # H3 shape policy: coherent but ne0%256!=0
    ("policy-h128", "reject", dict(config=dict(h=128)), 2, "shape policy"),
    ("policy-ffn384", "reject", dict(config=dict(ffn=384)), 2, "shape policy"),
    ("policy-qout128", "reject", dict(config=dict(nq=2, nkv=1, d=64)), 2,
     "shape policy"),
    # H6 predicted silent-accept gaps (characterization: expect run)
    ("gap-rope-scaling-type", "run",
     dict(meta_append=[("qwen3.rope.scaling.type", (STR, "yarn"))]), 2, "H=256"),
    ("gap-query-pre-attn-scalar", "run",
     dict(meta_append=[("qwen3.attention.query_pre_attn_scalar",
                        (F32, 64.0))]), 2, "H=256"),
]


def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN}", file=sys.stderr)
        return 2
    print(f"loadavg={os.getloadavg()} [VM t1] bin={BIN}")
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.gguf")
        for name, expect, kwargs, gen, needle in CASES:
            with open(path, "wb") as f:
                f.write(mp.build(**kwargs))
            try:
                p = subprocess.run(
                    ["taskset", "-c", "3", BIN, path,
                     "--ids", "97", "--gen", str(gen)],
                    capture_output=True, text=True, timeout=60)
                rc, out = p.returncode, p.stdout + p.stderr
            except subprocess.TimeoutExpired:
                rc, out = None, "timeout"
            cfg = [ln for ln in out.splitlines() if ln.startswith("config ")]
            err = [ln for ln in out.splitlines() if ln.startswith("error:")]
            gen_lines = [ln for ln in out.splitlines()
                         if ln.startswith("gen ")]
            if expect == "run":
                ok = (rc == 0 and needle in out and len(gen_lines) >= 1)
            else:
                ok = (rc == 1 and needle in out and bool(err))
            print(f"{'PASS' if ok else 'FAIL'} {expect:6s} {name:28s} "
                  f"rc={rc} gen={len(gen_lines)} "
                  f"{(cfg or err or [''])[0][:110]}", flush=True)
            if not ok:
                fails.append(name)
                print("   tail:", " | ".join(out.splitlines()[-3:]))
    print(f"cases={len(CASES)} failures={len(fails)} {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
