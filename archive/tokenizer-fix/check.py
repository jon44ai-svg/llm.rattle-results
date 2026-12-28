#!/usr/bin/env python3
"""s456 gates [VM t1]: user_defined added-token parse fix.

Adapted from tokenizer-golden/run_golden.py (s435):
- H1 golden: fixed Python mirror encoder (ReferenceEncoder +
  user_defined literal split, same semantics as the Rattle
  transform) vs committed mode-A reference ids
  (tokenizer-golden/golden.jsonl, llama-tokenize b13368
  --no-parse-special) on the exact s435 corpus
  (78 curated + 500 fuzz seed 207). Gate 578/578.
- H2 edges: candidate engine --raw prompt_ids == mirror ==
  live llama-tokenize mode A on user_defined literals
  (alone/embedded/adjacent/repeated/space-adjacent/partial)
  and control literals staying ordinary bytes.
- H3 identity: pp128/gen128 gen_sha 6f9867799d6f, default
  Paris ChatML prompt_ids == 40-id special-think list and
  answer mentions Paris, normal raw prompt ids unchanged
  vs unfixed encoder.
Bin in /tmp/s456 (build.sh). Identity gates are
contention-proof; no speed claim.
"""
import ast, hashlib, json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
sys.path.insert(0, os.path.join(ROOT, "fuzz-tokenizer"))
import gguf_ref  # noqa: E402
from reference import ReferenceEncoder, USER_DEFINED  # noqa: E402
from fuzz_roundtrip import CURATED, fuzz_corpus, MODEL_SHA  # noqa: E402

BIN = os.environ.get("TOKFix", "/tmp/s456/engine_tokfix")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
LLAMA = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-tokenize")
IDS_PP128 = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
CHATML_EXPECTED = [151644, 8948, 198, 2610, 525, 1207, 16948, 11,
                   3465, 553, 54364, 14817, 13, 1446, 525, 264,
                   10950, 17847, 13, 151645, 198, 151644, 872,
                   198, 3838, 374, 279, 6722, 315, 9625, 30,
                   151645, 198, 151644, 77091, 198, 151667, 271,
                   151668, 271]
EDGES = [
    "<think>hidden</think>",          # row 51
    "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "a<think>b",                      # embedded
    "<think></think>",                # adjacent
    "<think>x<think>y</think>",       # repeated
    "x <think> y",                    # space-adjacent
    "word </think> word",
    "<think>\n\n</think>\n\n",        # empty-think literal
    '<tool_call>{"name": "f"}</tool_call>',
    "<think", "<thin>", "<think >",   # partial: ordinary
    "<|im_end|>", "<|im_start|>x",    # control: ordinary
    "a<|endoftext|>b<think>c",        # control + user_defined
]

fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


class FixedEncoder(ReferenceEncoder):
    """Mirror of the Rattle s456 encode(): split on
    user_defined literals, leftmost-longest; fragments via
    the unfixed BPE encode; control literals ordinary."""

    def __init__(self, symbols, kinds, merges):
        super().__init__(symbols, kinds, merges)
        self.added = [(sym, i) for i, (sym, k)
                      in enumerate(zip(symbols, kinds))
                      if k == USER_DEFINED and sym]

    def encode(self, text):
        out, pos, frag = [], 0, 0
        while pos < len(text):
            best = None
            for sym, i in self.added:
                if text.startswith(sym, pos) and (
                        best is None or len(sym) > len(best[0])):
                    best = (sym, i)
            if best:
                out.extend(super().encode(text[frag:pos]))
                out.append(best[1])
                pos += len(best[0])
                frag = pos
            else:
                pos += 1
        out.extend(super().encode(text[frag:]))
        return out


def llama_ids(text):
    p = subprocess.run(
        [LLAMA, "-m", MODEL, "--stdin", "--ids", "--no-bos",
         "--no-escape", "--no-parse-special"],
        input=text.encode(), capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode()[-400:]
    return ast.literal_eval(p.stdout.decode().strip())


def run_engine(args, timeout=900):
    return subprocess.run(["taskset", "-c", "3", BIN, MODEL] + args,
                          capture_output=True, text=True,
                          timeout=timeout)


def prompt_ids(r):
    for ln in r.stdout.splitlines():
        if ln.startswith("prompt_ids "):
            return [int(x) for x in ln.split()[1].split(",")]
    return None


def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN} (run build.sh)",
              file=sys.stderr)
        return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    data = open(MODEL, "rb").read()
    assert hashlib.sha256(data).hexdigest() == MODEL_SHA
    g = gguf_ref.parse(data)
    args = (g.metadata["tokenizer.ggml.tokens"],
            g.metadata["tokenizer.ggml.token_type"],
            [tuple(m.split(" "))
             for m in g.metadata["tokenizer.ggml.merges"]])
    fixed, plain = FixedEncoder(*args), ReferenceEncoder(*args)
    print(f"user_defined added={fixed.added}", flush=True)

    # H1: golden corpus vs committed mode-A reference ids.
    texts = CURATED + fuzz_corpus(random.Random(207), 500)
    ref = {}
    with open(os.path.join(ROOT, "tokenizer-golden",
                           "golden.jsonl")) as fh:
        for ln in fh:
            row = json.loads(ln)
            ref[row["id"]] = row["ids"]
    assert len(texts) == 578 and len(ref) == 578
    bad = [i for i, t in enumerate(texts)
           if fixed.encode(t) != ref[i]]
    for i in bad:
        print(f"  mismatch row {i} {texts[i]!r:.120} "
              f"ours={fixed.encode(texts[i])} ref={ref[i]}")
    gate("H1 golden mode A", not bad,
         f"exact {578 - len(bad)}/578 mismatches={bad}")
    gate("H1 row51", fixed.encode(texts[51]) == [151667, 6263, 151668],
         f"{fixed.encode(texts[51])}")

    # H2: edges, engine == mirror == llama mode A.
    for text in EDGES:
        want = llama_ids(text)
        mirror = fixed.encode(text)
        r = run_engine(["--raw", "--prompt", text, "--gen", "1"])
        got = prompt_ids(r)
        ok = r.returncode == 0 and got == mirror == want
        gate(f"H2 edge {text!r:.60}", ok,
             f"engine={got} mirror={mirror} llamaA={want}")

    # H3: normal-prompt identity.
    normal = "What is the capital of France? Answer briefly."
    gate("H3 normal raw mirror==unfixed",
         fixed.encode(normal) == plain.encode(normal),
         f"{fixed.encode(normal)}")
    t0 = time.time()
    r = run_engine(["--ids", IDS_PP128, "--gen", "128",
                    "--chunk", "128"])
    gen = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    banner = [ln for ln in r.stdout.splitlines()
              if ln.startswith("v19-kvauto-tokfix ")]
    gate("H3 pp128gen128 gen_sha",
         r.returncode == 0 and sha == "6f9867799d6f",
         f"gen_sha={sha} wall_s={time.time() - t0:.1f} "
         f"banner={banner[0] if banner else ''}")
    r = run_engine([])
    text = ""
    if "text_begin\n" in r.stdout:
        text = r.stdout.split("text_begin\n")[1].split(
            "\ntext_end")[0]
    gate("H3 Paris prompt_ids",
         prompt_ids(r) == CHATML_EXPECTED,
         f"len={len(prompt_ids(r) or [])}")
    gate("H3 Paris answer",
         r.returncode == 0 and "Paris" in text, repr(text))

    print(f"{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
