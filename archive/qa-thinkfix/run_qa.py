#!/usr/bin/env python3
"""Sequential [VM t1] runs of the think-mask-patched engine.
Usage: python3 run_qa.py <set>   set in {smoke, qa512, qa1024}
Prompts/flags replicate ~/workspace/llm.rattle/qa-final/commands.txt
(fit prompting: Q1 empty-think, Q2/Q4 --date 26-12-2026 in system,
Q3/Q5 --think), greedy defaults (temp 0), taskset -c 3.
Raw stdout -> <name>.txt, stderr -> <name>.stderr.txt,
one line per run appended to commands.txt with loadavg + wall.
"""
import os
import pathlib
import shlex
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
BIN = str(HERE / "engine_thinkfix")
MODEL = str(pathlib.Path.home() / "workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
PP128 = ",".join(
    (HERE.parent / "engine-v12" / "ids_pp128.txt").read_text().split())

SETS = {
    "smoke": [
        ("regression_q3_think_gen8",
         ["--prompt", "What is the difference between JavaScript and TypeScript?",
          "--think", "--gen", "8"]),
        ("q1_capital_emptythink",
         ["--prompt", "What is the capital of France?", "--gen", "32"]),
        ("q2_potus_date",
         ["--prompt", "Who is the President of the United States (POTUS)?",
          "--date", "26-12-2026", "--gen", "64"]),
        ("q4_date_date",
         ["--prompt", "What is today's date? Answer in dd-mm-yyyy format.",
          "--date", "26-12-2026", "--gen", "32"]),
        ("pp128gen128", ["--ids", PP128, "--gen", "128"]),
    ],
    "qa512": [
        ("q3_js_ts_think512",
         ["--prompt", "What is the difference between JavaScript and TypeScript?",
          "--think", "--gen", "512"]),
        ("q5_sqrt_i_think512",
         ["--prompt", "What is the square root of i (the imaginary unit)?",
          "--think", "--gen", "512"]),
    ],
    "qa1024": [
        ("q3_js_ts_think1024",
         ["--prompt", "What is the difference between JavaScript and TypeScript?",
          "--think", "--gen", "1024"]),
        ("q5_sqrt_i_think1024",
         ["--prompt", "What is the square root of i (the imaginary unit)?",
          "--think", "--gen", "1024"]),
    ],
}


def main() -> int:
    which = sys.argv[1]
    for name, args in SETS[which]:
        cmd = ["taskset", "-c", "3", BIN, MODEL] + args
        load_before = os.getloadavg()
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        load_after = os.getloadavg()
        (HERE / f"{name}.txt").write_text(r.stdout)
        (HERE / f"{name}.stderr.txt").write_text(r.stderr)
        gen = [ln.split()[2] for ln in r.stdout.splitlines()
               if ln.startswith("gen ")]
        timing = [ln for ln in r.stdout.splitlines()
                  if ln.startswith("timing ")]
        line = (f"=== {name} : {shlex.join(cmd)}\n"
                f"{name} exit={r.returncode} wall_s={wall:.3f} "
                f"loadavg_before={load_before} loadavg_after={load_after} "
                f"gen_n={len(gen)} gen_first={gen[:3]} "
                f"think_start={'151667' in gen} think_end={'151668' in gen}\n"
                + ("\n".join(timing) + "\n" if timing else ""))
        with open(HERE / "commands.txt", "a") as f:
            f.write(line)
        print(line, flush=True)
        if r.returncode != 0:
            print(f"STDERR tail: {r.stderr[-500:]}", flush=True)
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
