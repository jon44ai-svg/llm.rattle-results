#!/usr/bin/env python3
"""[VM] tests for s553 S1-S5. Run: python3 test_preflight.py"""
import json, os, struct, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import preflight as pf

HERE = Path(__file__).parent
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name +
          (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def fake_elf(path, machine):
    head = bytearray(20)
    head[:4] = b"\x7fELF"; head[4] = 2; head[5] = 1
    struct.pack_into("<H", head, 18, machine)
    Path(path).write_bytes(bytes(head))


def model_ok(d):
    p = Path(d) / "Qwen3-0.6B-Q4_K_M.gguf"
    p.write_bytes(b"GGUF" + b"\0" * 100)
    return pf.check_model(str(p))


with tempfile.TemporaryDirectory() as d:
    # S1 ELF parser
    fake_elf(f"{d}/x86", 62); fake_elf(f"{d}/arm", 183)
    Path(f"{d}/junk").write_bytes(b"hello")
    Path(f"{d}/short").write_bytes(b"\x7fELF")
    check("S1 x86-64", pf.elf_machine(f"{d}/x86") == "x86-64")
    check("S1 aarch64", pf.elf_machine(f"{d}/arm") == "aarch64")
    check("S1 junk unknown", pf.elf_machine(f"{d}/junk") == "unknown")
    check("S1 short unknown", pf.elf_machine(f"{d}/short") == "unknown")
    check("S1 missing unknown", pf.elf_machine(f"{d}/nope") == "unknown")
    real = Path.home() / "workspace/openrattle-01736db1/rattle/build/rattle"
    if real.exists():
        check("S1 real pinned rattle is x86-64",
              pf.elf_machine(str(real)) == "x86-64")

    # S2 verdict matrix
    m = model_ok(d)
    v, _ = pf.verdict("aarch64", "x86-64", m, "/usr/bin/clang", True, False)
    check("S2 phone+x86 compiler -> READY_NEON_ONLY",
          v == "READY_NEON_ONLY", v)
    v, _ = pf.verdict("aarch64", "x86-64", m, None, True, False)
    check("S2 no clang -> BLOCKED", v == "BLOCKED_ENGINE_X86_ONLY", v)
    v, _ = pf.verdict("aarch64", "aarch64", m, "/c", True, False)
    check("S2 aarch64 compiler no opt-in -> not READY_ENGINE",
          v != "READY_ENGINE_BUILD", v)
    v, _ = pf.verdict("x86-64", "x86-64", m, "/c", False, True)
    check("S2 matching compiler + opt-in -> READY_ENGINE_BUILD",
          v == "READY_ENGINE_BUILD", v)
    missing = pf.check_model(f"{d}/qwen3-0.6b-q4_k_m.gguf")
    v, reasons = pf.verdict("aarch64", "x86-64", missing, "/c", True, False)
    check("S2 missing model -> MISSING_INPUT + candidates",
          v == "MISSING_INPUT" and any("candidates" in r for r in reasons),
          str(reasons))
    bad = Path(d) / "bad.gguf"; bad.write_bytes(b"version https://git-lfs")
    v, _ = pf.verdict("aarch64", "x86-64", pf.check_model(str(bad)),
                      "/c", True, False)
    check("S2 LFS-pointer model -> MISSING_INPUT", v == "MISSING_INPUT", v)
    check("S2 memory warning fires low",
          pf.memory_warning(512 * 1024, 400_000_000) is not None)
    check("S2 memory warning quiet high",
          pf.memory_warning(8 * 1024 * 1024, 400_000_000) is None)

    # S3 plan purity
    out = Path(d) / "out-plan"
    r = subprocess.run([sys.executable, str(HERE / "preflight.py"),
                        "plan", "--outdir", str(out)],
                       capture_output=True, text=True)
    check("S3 plan rc0 + no outdir created",
          r.returncode == 0 and not out.exists(), r.stdout + r.stderr)

    # S4 lock + summary; S5 engine refusal (x86 host fixture:
    # compiler unknown -> blocked path, no build run)
    out2 = Path(d) / "out-check"
    env = dict(os.environ); env.pop("S553_ENGINE_GO", None)
    r = subprocess.run([sys.executable, str(HERE / "preflight.py"),
                        "check", "--model", str(Path(d) / "Qwen3-0.6B-Q4_K_M.gguf"),
                        "--compiler", f"{d}/arm", "--outdir", str(out2)],
                       capture_output=True, text=True, env=env)
    summary = json.loads((out2 / "summary.json").read_text())
    check("S4 summary.json parseable + verdict/host/model keys",
          summary["verdict"] in ("READY_NEON_ONLY",
                                 "BLOCKED_ENGINE_X86_ONLY")
          and "host_arch" in summary and "model" in summary,
          str(summary.get("verdict")))
    check("S4 preflight log written",
          len(list(out2.glob("preflight-*.log"))) == 1)
    lock = out2 / ".s553.lock"; lock.mkdir()
    (lock / "holder").write_text("pid=999 ts=test")
    r = subprocess.run([sys.executable, str(HERE / "preflight.py"),
                        "check", "--outdir", str(out2)],
                       capture_output=True, text=True)
    check("S4 concurrent run refused rc4 + holder shown",
          r.returncode == 4 and "pid=999" in r.stderr,
          f"rc={r.returncode} {r.stderr}")
    lock.rmdir() if not list(lock.iterdir()) else None
    import shutil; shutil.rmtree(lock)
    r = subprocess.run([sys.executable, str(HERE / "preflight.py"),
                        "engine", "--model",
                        str(Path(d) / "Qwen3-0.6B-Q4_K_M.gguf"),
                        "--compiler", f"{d}/arm",
                        "--outdir", str(out2)],
                       capture_output=True, text=True, env=env)
    check("S5 engine refusal rc3 + blocker reasons, no build",
          r.returncode == 3 and "refused fast" in r.stdout
          and "s179" in r.stdout, f"rc={r.returncode} {r.stdout}")

    # neon resume (H3 logic [VM]): fake prior result, matching sha
    src = Path(d) / "test_neon.c"; src.write_text("int main(){return 0;}")
    import hashlib
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    (out2 / "neon-result.txt").write_text("prior")
    (out2 / "neon-result.sha").write_text(digest)
    r = subprocess.run([sys.executable, str(HERE / "preflight.py"),
                        "neon", "--model",
                        str(Path(d) / "Qwen3-0.6B-Q4_K_M.gguf"),
                        "--compiler", f"{d}/arm",
                        "--neon-src", str(src), "--outdir", str(out2)],
                       capture_output=True, text=True, env=env)
    check("H3-logic neon resume skips on hash match",
          r.returncode == 0 and "skipping (resume" in r.stdout,
          f"rc={r.returncode} {r.stdout}")

print(f"\n{len(fails)} failures" if fails else "\nALL PASS")
sys.exit(1 if fails else 0)
