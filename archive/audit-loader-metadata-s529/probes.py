#!/usr/bin/env python3
"""s529 loader metadata arch audit v2 probes [VM t1].

Tiny synthetic GGUFs via fuzz-gguf/metadata_probes.py:build run
against shipped engine-v19-kvauto (--ids 97 --gen 1, 15s timeout,
RLIMIT_AS 2GB). Each case pins expected accept/reject; H3 cases pin reject
(static inventory after hypotheses showed s276
reject_unimplemented, so H3 is expected to fail in the good
direction -- see README Hypotheses checked); exploratory
semantic-key cases pin accept (static inventory: key never read).
Exit 0 iff all match and crash+hang == 0.

Usage: ENGINE=/tmp/s529/engine python3 probes.py [substring]
"""
import json
import os
import resource
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
from metadata_probes import build, s, U32, F32, BOOL, STR, ARR  # noqa: E402

EPS = "qwen3.attention.layer_norm_rms_epsilon"
CASES = []


def C(name, expect, **kw):
    CASES.append((name, expect, kw))


def raw_kv(key_bytes, type_id, payload):
    return s(key_bytes) + struct.pack("<I", type_id) + payload


# control
C("base", "accept")
# H1 duplicates / overlap (s240)
C("dup-eps-valid-then-zero", "reject", meta_append=[(EPS, (F32, 0.0))])
C("dup-arch", "reject",
  meta_append=[("general.architecture", (STR, "llama"))])
C("dup-alignment", "reject", meta_append=[("general.alignment", (U32, 3))])
C("dup-tensor-output-norm", "reject",
  tensor_append=[("output_norm.weight", (128,), 0)])
C("alias-attn-q-onto-embd", "reject",
  offset_overrides={"blk.0.attn_q.weight": 0})
C("gap-extents", "accept", offset_gap=32)
# H2 optional wrong-type (s276) + missing-optional accepts
for key, bad in [
        ("qwen3.attention.value_length", (STR, "128")),
        ("qwen3.rope.dimension_count", (STR, "128")),
        ("tokenizer.ggml.model", (U32, 1)),
        ("tokenizer.ggml.pre", (U32, 1)),
        ("tokenizer.ggml.bos_token_id", (STR, "261")),
        ("tokenizer.ggml.eos_token_id", (STR, "258")),
        ("tokenizer.ggml.add_bos_token", (U32, 1)),
        ("general.alignment", (STR, "32")),
        ("tokenizer.ggml.tokens", (STR, "x")),
        ("tokenizer.ggml.merges", (STR, "x")),
        ("tokenizer.ggml.token_type", (STR, "x"))]:
    C(f"wrongtype-{key}", "reject", meta_replace={key: bad})
for key in ["qwen3.attention.value_length", "qwen3.rope.dimension_count",
            "tokenizer.ggml.model", "tokenizer.ggml.pre",
            "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.add_bos_token", "general.alignment"]:
    C(f"missing-{key}", "accept", meta_remove={key})
C("missing-tokens", "reject", meta_remove={"tokenizer.ggml.tokens"})
C("missing-merges", "reject", meta_remove={"tokenizer.ggml.merges"})
C("missing-token-type", "reject",
  meta_remove={"tokenizer.ggml.token_type"})
# H3 known-but-unimplemented (s276 reject_unimplemented?)
C("unimpl-rope-scaling-factor", "reject",
  meta_append=[("qwen3.rope.scaling.factor", (F32, 2.0))])
C("unimpl-sliding-window", "reject",
  meta_append=[("qwen3.attention.sliding_window", (U32, 4096))])
C("unimpl-add-eos", "reject",
  meta_append=[("tokenizer.ggml.add_eos_token", (BOOL, 1))])
# H3b semantic keys NOT in reject_unimplemented list (exploratory pin)
C("semantic-rope-scaling-type", "accept",
  meta_append=[("qwen3.rope.scaling.type", (STR, "yarn"))])
C("semantic-rope-scaling-orig-ctx", "accept",
  meta_append=[("qwen3.rope.scaling.original_context_length",
                (U32, 32768))])
C("semantic-padding-token-huge", "accept",
  meta_append=[("tokenizer.ggml.padding_token_id", (U32, 999999))])
C("semantic-padding-token-wrongtype", "accept",
  meta_append=[("tokenizer.ggml.padding_token_id", (STR, "x"))])
C("semantic-unknown-token-id", "accept",
  meta_append=[("tokenizer.ggml.unknown_token_id", (U32, 999999))])
C("semantic-chat-template", "accept",
  meta_append=[("tokenizer.chat_template", (STR, "{{ x }}"))])
C("semantic-chat-template-wrongtype", "accept",
  meta_append=[("tokenizer.chat_template", (U32, 1))])
C("semantic-add-space-prefix", "accept",
  meta_append=[("tokenizer.ggml.add_space_prefix", (BOOL, 1))])
C("decide-file-type-wrongtype", "accept",
  meta_append=[("general.file_type", (STR, "x"))])
C("decide-name-wrongtype", "accept",
  meta_append=[("general.name", (U32, 1))])
# H4 s236 fallback shapes (s299 shape policy?)
C("shape-h128", "reject", config=dict(h=128))
C("shape-ffn160", "reject", config=dict(ffn=160))
C("shape-d2", "reject", config=dict(d=2))
C("shape-d6", "reject", config=dict(d=6))
# H5 decide pins
C("bos-400-rows512-tokens262", "accept",
  meta_replace={"tokenizer.ggml.bos_token_id": (U32, 400)})
C("eos-511", "accept",
  meta_replace={"tokenizer.ggml.eos_token_id": (U32, 511)})
C("context-huge", "accept", config=dict(context=4294967295))
C("gguf-v2", "accept", version=2)
# H6 BOOL / UTF-8 / empty-array elem type
C("bool-add-bos-2", "accept",
  meta_replace={"tokenizer.ggml.add_bos_token": (BOOL, 2)})
C("unknown-key-invalid-utf8", "accept",
  meta_append=[(b"\xff\xfe", raw_kv(b"\xff\xfe", U32,
                                    struct.pack("<I", 1)))])
C("empty-array-elem13", "accept",
  meta_append=[("x.unknown", raw_kv(b"x.unknown", ARR,
                                    struct.pack("<IQ", 13, 0)))])
C("empty-array-elem99", "accept",
  meta_append=[("x.unknown", raw_kv(b"x.unknown", ARR,
                                    struct.pack("<IQ", 99, 0)))])
C("nonempty-array-elem13", "reject",
  meta_append=[("x.unknown", raw_kv(b"x.unknown", ARR,
                                    struct.pack("<IQ", 13, 1) + b"\x00"))])
# arch-prefix discipline: dims under wrong arch prefix = missing
C("arch-prefix-llama-ctx", "reject",
  meta_remove={"qwen3.context_length"},
  meta_append=[("llama.context_length", (U32, 16))])


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def main():
    engine = os.environ.get("ENGINE", "/tmp/s529/engine")
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    results, fails = [], 0
    with tempfile.TemporaryDirectory() as td:
        for name, expect, kw in CASES:
            if filt and filt not in name:
                continue
            path = os.path.join(td, "case.gguf")
            with open(path, "wb") as f:
                f.write(build(**kw))
            try:
                p = subprocess.run(
                    [engine, path, "--ids", "97", "--gen", "1"],
                    capture_output=True, text=True, timeout=15,
                    preexec_fn=limits)
                rc, out = p.returncode, (p.stdout + p.stderr)
            except subprocess.TimeoutExpired:
                rc, out = None, "timeout"
            if rc is None:
                verdict = "hang"
            elif rc < 0:
                verdict = "crash"
            elif rc == 0:
                verdict = "accept"
            else:
                verdict = "reject"
            ok = verdict == expect
            fails += 0 if ok else 1
            last = out.strip().splitlines()[-1][:160] if out.strip() else ""
            results.append(dict(name=name, expect=expect,
                                verdict=verdict, rc=rc, ok=ok,
                                tail=last))
            print(f"{'OK ' if ok else 'FAIL'} {name}: "
                  f"expect={expect} got={verdict} rc={rc} {last}")
    crash = sum(r["verdict"] in ("crash", "hang") for r in results)
    print(f"\n{len(results)} cases, {fails} mismatches, "
          f"crash+hang={crash}")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    return 1 if fails or crash else 0


if __name__ == "__main__":
    sys.exit(main())
