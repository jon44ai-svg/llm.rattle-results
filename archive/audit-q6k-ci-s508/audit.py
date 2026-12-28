#!/usr/bin/env python3
"""s508: q6k proved-crate CI audit (stdlib, [VM], no compiler).

Checks H1-H9 from README.md against ci.yml, the two q6 crates,
and tools/check_proved_ci.py (incl. mutation tests of the real
gate script on a mutated copy in a temp dir). Exit 0 always:
this is an audit, findings are printed, not gated.
"""
import difflib, importlib.util, pathlib, re, shutil, subprocess
import sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CI = (ROOT / ".github/workflows/ci.yml").read_text()
Q6 = ["q6k-block", "matvec-q6-proved"]

# Split jobs: lines "  <name>:" at 2-space indent under jobs:.
jobs, cur = {}, None
for line in CI.splitlines():
    m = re.match(r"^  ([a-z][a-z0-9-]*):\s*$", line)
    if m:
        cur = m.group(1); jobs[cur] = []
    elif cur:
        jobs[cur].append(line)
jobs = {k: "\n".join(v) for k, v in jobs.items()}
print("jobs:", sorted(jobs))

print("\n== H1 proved wiring ==")
proved = jobs.get("proved", "")
for c in Q6:
    tgt = f"//examples/{c}:{c.replace('-', '_')}"
    print(c, "staged-in-loop:", bool(re.search(
        r"for c in [^\n]*\b" + c + r"\b", proved)),
        "| exact target:", tgt in proved,
        "| binary run:", f'"$BIN/{c}/{c.replace("-", "_")}"' in proved,
        "| oracle --check:", f"crates/{c}/oracle.py --check" in proved,
        "| BUILD name ok:", f'name = "{c.replace("-", "_")}"' in
        (ROOT / "crates" / c / "BUILD.bazel").read_text())
print("stage copies BUILD/src/specs/proofs:",
      all(s in proved for s in ['"crates/$c/BUILD.bazel"',
          '"crates/$c/src"', '"crates/$c/specs"', '"crates/$c/proofs"']))
print("compiler sha256sum -c:", "sha256sum -c" in proved,
      "| pinned env:", all(k in CI for k in
      ["OPENRATTLE_COMMIT:", "COMPILER_RUN_ID:", "COMPILER_SHA256:"]))
unpinned = re.findall(r"uses:\s*(\S+@(?!([0-9a-f]{40})\b)\S*)", CI)
print("unpinned actions:", unpinned or "none")

print("\n== H2 per-push coverage asymmetry ==")
for job in ["python", "unproved", "proved"]:
    body = jobs.get(job, "")
    print(job, {c: body.count(c) for c in Q6},
          "| q6 oracle selftest:", "q6k-block/oracle.py --selftest" in body,
          "| matvec-q6 oracle selftest:",
          "matvec-q6-proved/oracle.py --selftest" in body,
          "| matvec-q6 unproved build:",
          "matvec-q6-proved/src/main.rt" in body)

print("\n== H3 trigger latency ==")
head = CI.split("jobs:")[0]
print("push main:", "push:" in head, "| schedule cron:",
      re.findall(r'cron:\s*"([^"]+)"', head),
      "| proved if dispatch/schedule only:",
      "github.event_name == 'schedule'" in proved
      and "inputs.proved" in proved
      and "push" not in proved.split("runs-on")[0],
      "| paths filter anywhere:", "paths:" in CI)

print("\n== H4 check_proved_ci.py mutation tests ==")
def run_gate(ci_text):
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        (td / ".github/workflows").mkdir(parents=True)
        (td / ".github/workflows/ci.yml").write_text(ci_text)
        (td / "tools").mkdir()
        shutil.copy(ROOT / "tools/check_proved_ci.py",
                    td / "tools/check_proved_ci.py")
        for c in ["q4k-asm", "q4k-block", "q6k-block",
                  "matvec-proved", "matvec-q6-proved"]:
            (td / "crates" / c).mkdir(parents=True)
            (td / "crates" / c / "BUILD.bazel").write_text("# stub\n")
        r = subprocess.run([sys.executable,
                            str(td / "tools/check_proved_ci.py")],
                           capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:]
print("baseline:", run_gate(CI))
MUTS = {
 "a delete matvec-q6 oracle --check line":
   CI.replace("python3 crates/matvec-q6-proved/oracle.py --check"
              " < /tmp/matvec-q6-proved.out\n", ""),
 "b drop matvec-q6 from staging loop only":
   CI.replace("for c in q4k-asm q4k-block q6k-block matvec-proved"
              " matvec-q6-proved; do",
              "for c in q4k-asm q4k-block q6k-block matvec-proved; do"),
 "c rename bazel target suffix :q6k_block_typo":
   CI.replace("//examples/q6k-block:q6k_block",
              "//examples/q6k-block:q6k_block_typo"),
 "d delete q6k binary-run line":
   CI.replace('"$BIN/q6k-block/q6k_block" > /tmp/q6k-proved.out\n', ""),
 "e delete both q6 oracle lines + staging (combined)":
   CI.replace("python3 crates/q6k-block/oracle.py --check"
              " < /tmp/q6k-proved.out\n", "")
     .replace("python3 crates/matvec-q6-proved/oracle.py --check"
              " < /tmp/matvec-q6-proved.out\n", ""),
 "f control: delete q6k-block name everywhere in proved":
   CI.replace("q6k-block", "q6k-blockX"),
}
for name, mut in MUTS.items():
    assert mut != CI, name
    print(name, "-> gate:", run_gate(mut))

print("\n== H5 holes/axioms/trusted ==")
for c in Q6:
    for p in sorted((ROOT / "crates" / c).rglob("*")):
        if p.suffix in (".rt", ".antt"):
            t = p.read_text()
            hits = {w: len(re.findall(r"\b" + w + r"\b", t, re.I))
                    for w in ["axiom", "admit", "sorry", "hole",
                              "unconfined", "trusted"]}
            hits = {k: v for k, v in hits.items() if v}
            if hits:
                print(p.relative_to(ROOT), hits)

print("\n== H6 duplication drift ==")
def txt(c, rel):
    return (ROOT / "crates" / c / rel).read_text()
for rel in ["specs/Maddubs.antt", "proofs/Maddubs.antt",
            "specs/Lib.antt", "proofs/Lib.antt",
            "proofs/Invariants.antt", "src/main.rt"]:
    a, b = txt("q6k-block", rel), txt("matvec-q6-proved", rel)
    b_ren = b.replace("matvec_q6_proved", "q6k_block")
    d = list(difflib.unified_diff(a.splitlines(),
                                  b_ren.splitlines(), lineterm=""))
    print(rel, "identical:", a == b,
          "| identical-modulo-rename:", a == b_ren,
          "| diff lines modulo rename:", len(d),
          f"({len(a.splitlines())} vs {len(b.splitlines())} lines)")

print("\n== H7 oracles: selftest + --check negative ==")
for c in Q6:
    p = ROOT / "crates" / c / "oracle.py"
    r = subprocess.run([sys.executable, str(p), "--selftest"],
                       capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location("orc", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    lines = mod.expected_lines()
    good = subprocess.run([sys.executable, str(p), "--check"],
                          input="\n".join(lines) + "\n",
                          capture_output=True, text=True)
    bad = list(lines)
    for i, l in enumerate(bad):
        if re.search(r"\d", l) and "=" in l:
            bad[i] = re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10),
                            l, count=1); break
    neg = subprocess.run([sys.executable, str(p), "--check"],
                         input="\n".join(bad) + "\n",
                         capture_output=True, text=True)
    trunc = subprocess.run([sys.executable, str(p), "--check"],
                           input="\n".join(lines[:-1]) + "\n",
                           capture_output=True, text=True)
    print(c, "selftest rc", r.returncode, (r.stdout + r.stderr).strip()[-80:],
          "| synthetic-good rc", good.returncode,
          "| one-digit-mutant rc", neg.returncode,
          "| truncated rc", trunc.returncode,
          f"| {len(lines)} expected lines")

print("\n== H8 doc staleness ==")
for c in Q6:
    for p in sorted((ROOT / "crates" / c).glob("*.md")):
        t = p.read_text()
        print(p.relative_to(ROOT),
              "| mentions 52046339271:", "52046339271" in t,
              "| awaiting:", t.lower().count("awaiting"),
              "| expected remaining:", "expected remaining" in t.lower(),
              "| unproved only:", "unproved only" in t.lower())

print("\n== H9 cache ==")
print("key crates/**:", "hashFiles('crates/**')" in proved,
      "| restore-keys fallback:", "restore-keys:" in proved,
      "| save success-only:",
      "success() && steps.bazel-cache.outputs.cache-hit" in proved,
      "| timeout-minutes:", re.findall(r"timeout-minutes:\s*(\d+)", proved))
