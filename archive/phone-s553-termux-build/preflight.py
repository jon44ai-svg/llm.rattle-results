#!/usr/bin/env python3
"""s553 phone Termux build preflight (stdlib only).

Detects whether the shipped Rattle engine can build on this device
(today: no -- compiler binary and codegen are x86-64-only, see
README.md), whether the NEON C oracle can build+run instead, and
whether inputs (model, compiler, clang) are present and sane.

Modes: plan | check | neon | engine. Exit codes:
  0 ready (neon done / check READY_*)   2 missing input / usage
  3 blocked: engine x86-only            4 lock held by another run
Never execs a foreign-arch binary to probe it; ELF e_machine is
parsed from bytes. Writes only under --outdir (default ~/s553-out).
No /tmp, no downloads, no pkg install.
"""
import argparse, hashlib, json, os, platform, shutil, struct
import subprocess, sys, time
from pathlib import Path

EXIT_OK, EXIT_MISSING, EXIT_BLOCKED, EXIT_LOCK = 0, 2, 3, 4
E_MACHINE = {62: "x86-64", 183: "aarch64", 40: "arm", 243: "riscv"}
NOEXEC_PREFIXES = ("/sdcard", "/storage", "/mnt/sdcard")
START = time.monotonic()


def beat(msg):
    print(f"[{time.monotonic() - START:6.1f}s] {msg}", flush=True)


def elf_machine(path):
    """e_machine name from ELF header bytes; 'unknown' if not ELF."""
    try:
        with open(path, "rb") as f:
            head = f.read(20)
    except OSError:
        return "unknown"
    if len(head) < 20 or head[:4] != b"\x7fELF":
        return "unknown"
    endian = "<" if head[5] == 1 else ">"
    code = struct.unpack(endian + "H", head[18:20])[0]
    return E_MACHINE.get(code, f"machine-{code}")


def cpu_features(cpuinfo_text):
    for line in cpuinfo_text.splitlines():
        if line.startswith("Features"):
            return line.split(":", 1)[1].split()
    return []


def mem_available_kb(meminfo_text):
    for line in meminfo_text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return None


def model_candidates(model_path):
    """Case-insensitive siblings, for the exact-case typo case."""
    p = Path(model_path)
    if not p.parent.is_dir():
        return []
    return sorted(str(c) for c in p.parent.iterdir()
                  if c.name.lower() == p.name.lower()
                  and str(c) != str(p))


def check_model(model_path):
    p = Path(model_path)
    info = {"path": str(p), "exists": p.is_file(), "size": None,
            "gguf_magic": False, "candidates": []}
    if p.is_file():
        info["size"] = p.stat().st_size
        with open(p, "rb") as f:
            info["gguf_magic"] = f.read(4) == b"GGUF"
    else:
        info["candidates"] = model_candidates(model_path)
    return info


def memory_warning(mem_kb, model_size):
    if mem_kb is None:
        return "MemAvailable unreadable; memory budget unverified"
    need = max(2 * 1024**3, 3 * (model_size or 0))
    if mem_kb * 1024 < need:
        return (f"MemAvailable {mem_kb // 1024} MiB < budget "
                f"{need // 1024**2} MiB (repack copies); Android may "
                f"kill Termux whole -- close heavy apps/servers first")
    return None


def verdict(host_arch, compiler_machine, model, clang, dotprod,
            engine_go):
    """Pure verdict matrix (S2). Returns (verdict, [reasons])."""
    reasons = []
    if not model["exists"]:
        reasons.append(f"model not found: {model['path']}")
        if model["candidates"]:
            reasons.append("case-insensitive candidates: "
                           + ", ".join(model["candidates"]))
        return "MISSING_INPUT", reasons
    if not model["gguf_magic"]:
        return "MISSING_INPUT", [f"model lacks GGUF magic: "
                                  f"{model['path']} (LFS pointer?)"]
    engine_blocked = []
    if compiler_machine == "unknown":
        engine_blocked.append("compiler absent or not an ELF binary")
    elif compiler_machine != host_arch:
        engine_blocked.append(
            f"compiler is {compiler_machine}, host is {host_arch}: "
            f"will not exec (exec format error)")
    if host_arch == "aarch64":
        engine_blocked.append(
            "rattle codegen is x86-only (--processor x86-64-v3/v4; "
            "no aarch64 target, UPSTREAM-ASKS #5)")
    if not engine_blocked and engine_go:
        return "READY_ENGINE_BUILD", ["aarch64 compiler + explicit "
                                       "S553_ENGINE_GO=1 opt-in"]
    if not engine_blocked and not engine_go:
        reasons.append("engine build possible in principle but "
                       "unverified on-device; needs S553_ENGINE_GO=1")
    neon_ready = bool(clang) and (dotprod or host_arch != "aarch64")
    if neon_ready and engine_blocked:
        return "READY_NEON_ONLY", engine_blocked
    if engine_blocked:
        if not clang:
            engine_blocked.append("clang missing (Termux: pkg "
                                  "install clang -- not run for you)")
        if host_arch == "aarch64" and not dotprod:
            engine_blocked.append("asimddp absent: SDOT oracle "
                                  "cannot run on this CPU")
        return "BLOCKED_ENGINE_X86_ONLY", engine_blocked
    return "READY_NEON_ONLY", reasons


def gather(args):
    host = platform.machine()
    host = {"arm64": "aarch64", "amd64": "x86-64",
            "x86_64": "x86-64"}.get(host, host)
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace") \
        if Path("/proc/cpuinfo").exists() else ""
    meminfo = Path("/proc/meminfo").read_text(errors="replace") \
        if Path("/proc/meminfo").exists() else ""
    feats = cpu_features(cpuinfo)
    model = check_model(args.model)
    mem_kb = mem_available_kb(meminfo)
    warnings = []
    for label, path in (("model", args.model),
                        ("compiler", args.compiler),
                        ("outdir", args.outdir)):
        if str(path).startswith(NOEXEC_PREFIXES):
            warnings.append(f"{label} under noexec storage "
                            f"({path}); keep builds in Termux home")
    mw = memory_warning(mem_kb, model["size"])
    if mw:
        warnings.append(mw)
    info = {
        "host_arch": host,
        "dotprod_asimddp": "asimddp" in feats,
        "mem_available_mib": None if mem_kb is None else mem_kb // 1024,
        "disk_free_mib": shutil.disk_usage(
            str(Path(args.outdir).expanduser().parent
                if not Path(args.outdir).expanduser().exists()
                else args.outdir)).free // 1024**2,
        "tools": {t: shutil.which(t)
                  for t in ("clang", "python3", "git", "sha256sum")},
        "model": model,
        "compiler": {"path": args.compiler,
                     "machine": elf_machine(args.compiler)
                     if args.compiler else "unknown"},
        "warnings": warnings,
    }
    v, reasons = verdict(host, info["compiler"]["machine"], model,
                         info["tools"]["clang"],
                         info["dotprod_asimddp"],
                         os.environ.get("S553_ENGINE_GO") == "1")
    info["verdict"], info["reasons"] = v, reasons
    return info


class Lock:
    def __init__(self, outdir):
        self.dir = Path(outdir) / ".s553.lock"

    def __enter__(self):
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.dir.mkdir()
        except FileExistsError:
            holder = ""
            try:
                holder = (self.dir / "holder").read_text().strip()
            except OSError:
                pass
            print(f"another s553 run holds the lock ({holder}); "
                  f"if stale, remove {self.dir}", file=sys.stderr)
            raise SystemExit(EXIT_LOCK)
        (self.dir / "holder").write_text(
            f"pid={os.getpid()} ts={time.strftime('%FT%T')}")
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.dir, ignore_errors=True)


def write_summary(args, info):
    out = Path(args.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    lines = [f"verdict: {info['verdict']}"] + \
            [f"reason: {r}" for r in info["reasons"]] + \
            [f"warning: {w}" for w in info["warnings"]] + \
            [json.dumps(info, indent=2)]
    (out / f"preflight-{stamp}.log").write_text("\n".join(lines))
    beat(f"wrote {out}/summary.json + preflight-{stamp}.log")


def print_info(info):
    beat(f"host={info['host_arch']} asimddp={info['dotprod_asimddp']} "
         f"MemAvailable={info['mem_available_mib']}MiB "
         f"disk_free={info['disk_free_mib']}MiB")
    beat(f"model exists={info['model']['exists']} "
         f"size={info['model']['size']} gguf={info['model']['gguf_magic']}")
    beat(f"compiler machine={info['compiler']['machine']} "
         f"clang={info['tools']['clang']}")
    for w in info["warnings"]:
        beat(f"WARNING: {w}")
    beat(f"VERDICT: {info['verdict']}")
    for r in info["reasons"]:
        beat(f"  - {r}")


def exit_for(v):
    return {"READY_NEON_ONLY": EXIT_OK, "READY_ENGINE_BUILD": EXIT_OK,
            "MISSING_INPUT": EXIT_MISSING}.get(v, EXIT_BLOCKED)


def neon_mode(args, info):
    src = Path(args.neon_src).expanduser()
    if not src.is_file():
        beat(f"NEON source not found: {src} (copy perf-neon/"
             f"test_neon.c + neon_kernel.h next to it)")
        return EXIT_MISSING
    out = Path(args.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    result = out / "neon-result.txt"
    stamp = out / "neon-result.sha"
    if (not args.force and result.is_file() and stamp.is_file()
            and stamp.read_text().strip() == digest):
        beat(f"neon: prior result for source sha {digest} exists; "
             f"skipping (resume; --force redoes)")
        return EXIT_OK
    if not info["tools"]["clang"]:
        beat("clang missing; Termux: pkg install clang "
             "(not run for you)")
        return EXIT_MISSING
    if info["host_arch"] == "aarch64" and not info["dotprod_asimddp"]:
        beat("asimddp absent: SDOT oracle cannot run here; stop")
        return EXIT_BLOCKED
    exe = out / "test_neon"
    cmd = [info["tools"]["clang"], "-O2", "-std=c11", "-Wall",
           "-Wextra", "-I", str(src.parent),
           "-o", str(exe), str(src)]
    if info["host_arch"] == "aarch64":
        cmd[1:1] = ["-march=armv8.2-a+dotprod"]
    beat("neon build: " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        beat(f"clang failed rc={r.returncode}\n{r.stderr[-2000:]}")
        return EXIT_MISSING
    beat("neon run (oracle exactness) ...")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    result.write_text(r.stdout + r.stderr)
    beat(f"neon rc={r.returncode}; output in {result}")
    print(r.stdout[-2000:])
    if r.returncode == 0:
        stamp.write_text(digest)
    return EXIT_OK if r.returncode == 0 else EXIT_BLOCKED


def engine_mode(args, info):
    if info["verdict"] != "READY_ENGINE_BUILD":
        beat("engine build refused fast (no doomed compile):")
        for r in info["reasons"]:
            beat(f"  - {r}")
        beat("engine build remains s179, gated on upstream "
             "aarch64 codegen (UPSTREAM-ASKS #5)")
        return exit_for(info["verdict"]) \
            if info["verdict"] == "MISSING_INPUT" else EXIT_BLOCKED
    beat("READY_ENGINE_BUILD but UNVERIFIED on-device; exact "
         "command to review/run manually (not auto-run):")
    print(f"  OUT={args.outdir}/engine-build OPENRATTLE_ROOT="
          f"{Path(args.compiler).parent.parent} "
          f"bash engine-v19-kvauto/build.sh")
    return EXIT_OK


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("plan", "check", "neon",
                                     "engine"))
    ap.add_argument("--model", default=os.path.expanduser(
        "~/models/Qwen3-0.6B-Q4_K_M.gguf"))
    ap.add_argument("--compiler", default=os.path.expanduser(
        "~/s553/rattle"))
    ap.add_argument("--neon-src", default=os.path.expanduser(
        "~/s553/test_neon.c"))
    ap.add_argument("--outdir", default=os.path.expanduser(
        "~/s553-out"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "plan":
        print("plan (spawns nothing, writes nothing):")
        print(f"  1. check   preflight -> {args.outdir}/summary.json"
              f" (<10s)")
        print(f"  2. neon    clang -march=armv8.2-a+dotprod "
              f"{args.neon_src} + oracle run (~1min, resumable)")
        print(f"  3. engine  refuse fast while x86-only; build "
              f"only if READY_ENGINE_BUILD + S553_ENGINE_GO=1")
        print(f"  model={args.model}\n  compiler={args.compiler}")
        return EXIT_OK
    with Lock(args.outdir):
        beat(f"s553 {args.mode} start")
        info = gather(args)
        print_info(info)
        write_summary(args, info)
        if args.mode == "check":
            return exit_for(info["verdict"])
        if args.mode == "neon":
            if info["verdict"] == "MISSING_INPUT":
                return EXIT_MISSING
            return neon_mode(args, info)
        return engine_mode(args, info)


if __name__ == "__main__":
    sys.exit(main())
