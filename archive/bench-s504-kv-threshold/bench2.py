#!/usr/bin/env python3
"""s504 run2: raw-enumeration long prompt, f32 vs f16, one run/arm.
Per-chunk prefill ms + per-step decode ms vs ctx from engine log;
paired by ctx bucket. See README rerun hypotheses (committed first)."""
import hashlib, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = "/tmp/bench6/engine_v19kvauto"
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENUM_N = int(os.environ.get("ENUM_N", "500"))
PROMPT = "\n".join(str(i) for i in range(1, ENUM_N + 1)) + "\n"
GEN = os.environ.get("GEN", "128")


def memavail_kb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1])
    return 0


def wait_mem(kv):
    # cap ~2020: repack RSS ~455MB + KV 442MiB f32 / 221MiB f16 + slack
    need = 1_150_000 if kv == "f32" else 900_000
    t0 = time.time()
    while memavail_kb() < need:
        if time.time() - t0 > 600:
            print(f"MEMGUARD timeout {kv} avail={memavail_kb()} need={need}",
                  flush=True)
            return False
        print(f"memguard wait {kv} avail_kb={memavail_kb()} need_kb={need} "
              f"loadavg={os.getloadavg()}", flush=True)
        time.sleep(15)
    return True


def parse(path):
    t = open(path).read()
    chunks = [(int(a), int(b), float(c)) for a, b, c in re.findall(
        r"chunk pos=(\d+) n=(\d+) t=\d+ phase=prefill ms=([\d.]+)", t)]
    steps = [(int(a), float(b)) for a, b in re.findall(
        r"step pos=(\d+) tok=\d+ phase=decode ms=([\d.]+)", t)]
    gen = [ln.split()[2] for ln in t.splitlines() if ln.startswith("gen ")]
    timing = next((ln for ln in t.splitlines()
                   if ln.startswith("timing ")), "?")
    banner = next((ln for ln in t.splitlines()
                   if ln.startswith("v19-kvauto ")), "?")
    pl = re.search(r"prompt_len=(\d+)", t)
    hwm = [int(x) for x in re.findall(r"hwm_kb=(\d+)", t)]
    return dict(chunks=chunks, steps=steps, gen_n=len(gen),
                gen_sha=hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
                timing=timing, banner=banner,
                prompt_len=int(pl.group(1)) if pl else None,
                hwm_kb=max(hwm) if hwm else None)


def bucket_ms_per_tok(chunks, lo, hi):
    vals = [ms / n for pos, n, ms in chunks if lo <= pos < hi]
    return statistics.median(vals) if vals else None


def main():
    order = os.environ.get("ORDER", "f32,f16").split(",")
    print(f"start loadavg={os.getloadavg()} memavail_kb={memavail_kb()} "
          f"order={order} gen={GEN} [VM t1] cpu=3 repack chunk128",
          flush=True)
    res = {}
    for kv in order:
        if not wait_mem(kv):
            print(f"SKIP {kv} memguard", flush=True)
            continue
        out = os.path.join(HERE, f"run{os.environ.get('TAG','2')}_enum{ENUM_N}_{kv}.txt")
        cmd = ["taskset", "-c", "3", BIN, MODEL, "--prefill", "repack",
               "--chunk", "128", "--raw", "--prompt", PROMPT,
               "--gen", GEN, "--kv", kv]
        print(f"[{kv}] start loadavg={os.getloadavg()} "
              f"memavail_kb={memavail_kb()}", flush=True)
        t0 = time.time()
        with open(out, "w") as f:
            rc = subprocess.run(cmd, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        wall = time.time() - t0
        r = parse(out)
        res[kv] = r
        print(f"[{kv}] rc={rc} wall_s={wall:.1f} prompt_len={r['prompt_len']} "
              f"gen_n={r['gen_n']} gen_sha={r['gen_sha']} "
              f"hwm_kb={r['hwm_kb']} loadavg_end={os.getloadavg()}",
              flush=True)
        print(f"[{kv}] {r['banner']}", flush=True)
        print(f"[{kv}] {r['timing']}", flush=True)
    if len(res) == 2:
        print("\n== prefill ms/token by chunk-start ctx bucket [VM t1], "
              "ratio f32/f16 (>1 = f16 faster)")
        for lo in range(0, 2048, 256):
            a = bucket_ms_per_tok(res["f32"]["chunks"], lo, lo + 256)
            b = bucket_ms_per_tok(res["f16"]["chunks"], lo, lo + 256)
            if a and b:
                print(f"  ctx[{lo},{lo+256}): f32={a:.3f} f16={b:.3f} "
                      f"f32/f16={a/b:.3f}")
        for kv in ("f32", "f16"):
            st = [ms for _, ms in res[kv]["steps"]]
            if st:
                print(f"  decode {kv}: n={len(st)} median_ms="
                      f"{statistics.median(st):.2f} "
                      f"first32={statistics.median(st[:32]):.2f} "
                      f"last32={statistics.median(st[-32:]):.2f}")
        a = statistics.median([ms for _, ms in res["f32"]["steps"]])
        b = statistics.median([ms for _, ms in res["f16"]["steps"]])
        print(f"  decode median step ratio f32/f16={a/b:.3f} "
              f"(>1 = f16 faster) at ctx~{res['f32']['prompt_len']}+64")
        print(f"  hwm delta f16-f32 kb="
              f"{res['f16']['hwm_kb']-res['f32']['hwm_kb']}")


if __name__ == "__main__":
    main()
