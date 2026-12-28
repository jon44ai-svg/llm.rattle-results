#!/usr/bin/env python3
"""perf-logits engine = engine-v12 + --logits-eval (nothing else).

Patches (all anchor-asserted, count==1):
 1. logits_body.rt inserted before the RSS self-report section
    (requantizer + eval/bench fns).
 2. --logits-eval flag.
 3. At load (after print_rss after_load): stream-requantize
    token_embd Q6_K -> Q4_K r64-nib (logits only; embedding and
    generation stay Q6, so hidden states/trajectory are v12's).
 4. Capture final-norm hn at both logits sites (prefill last
    chunk, decode need_logits).
 5. After generation: eval_logits (agreement vs Q6 r32-i8 on the
    captured states + interleaved paired matvec bench).
Generation path itself is untouched: gen ids must match v12.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v12", "engine.rt")
BODY = os.path.join(HERE, "logits_body.rt")
OUT = os.path.join(HERE, "engine_logits.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(SRC).read()
    body = open(BODY).read()

    src = sub1(src, "// ---------- engine-v2: RSS self-report ----------",
               body + "\n// ---------- engine-v2: RSS self-report ----------",
               "insert body")

    src = sub1(src,
               "    let mut debug = false; // top5 + checksum in the timed loop\n",
               "    let mut debug = false; // top5 + checksum in the timed loop\n"
               "    let mut logits_eval = false; // perf-logits\n"
               "    let mut logits_quant: usize = 0; // 0 qkx2 1 qkx1 2 minmax\n",
               "flag var")
    src = sub1(src,
               """        } else if arg == "--debug" {
            debug = true;
""",
               """        } else if arg == "--debug" {
            debug = true;
        } else if arg == "--logits-eval" {
            logits_eval = true;
""",
               "flag parse")

    src = sub1(src,
               '            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n',
               '            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n'
               '            || arg == "--logits-quant"\n',
               "quant flag list")
    src = sub1(src,
               """            } else if val == "repack" {""",
               """            } else if arg == "--logits-quant" {
                if val == "qkx2" {
                    logits_quant = 0;
                } else if val == "qkx1" {
                    logits_quant = 1;
                } else if val == "minmax" {
                    logits_quant = 2;
                } else {
                    fail(format!("bad --logits-quant {} (qkx2|qkx1|minmax)",
                                 val));
                }
                logits_eval = true;
            } else if val == "repack" {""",
               "quant flag parse")

    src = sub1(src, '    print_rss("after_load");\n',
               '    print_rss("after_load");\n'
               "    // perf-logits: requantize tied logits matrix at load.\n"
               "    let mut le_q4rep: Option<RepQ4Nib64> = None;\n"
               "    if logits_eval {\n"
               "        le_q4rep = Some(requant_wout(&file, data_start, wout, logits_quant));\n"
               "    }\n",
               "requant at load")

    src = sub1(src, "    let mut generated: Vec<usize> = Vec::new();\n",
               "    let mut generated: Vec<usize> = Vec::new();\n"
               "    let mut cap_hn: Vec<f32> = Vec::new(); // perf-logits\n"
               "    let mut cap_pos: Vec<usize> = Vec::new();\n",
               "cap buffers")

    src = sub1(src,
               """                rmsnorm_into(&x, &output_norm, &mut hn, h, cfg.eps);
                if arena_opt.is_some() {""",
               """                rmsnorm_into(&x, &output_norm, &mut hn, h, cfg.eps);
                if logits_eval {
                    let mut ci = 0;
                    while ci < h { cap_hn.push(hn[ci]); ci += 1; }
                    cap_pos.push(prompt.len() - 1);
                }
                if arena_opt.is_some() {""",
               "capture prefill hn")

    src = sub1(src,
               """            rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);
            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);""",
               """            rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
                                &mut acts, &mut qstats);
            if logits_eval {
                let mut ci = 0;
                while ci < h { cap_hn.push(hn[ci]); ci += 1; }
                cap_pos.push(pos);
            }
            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);""",
               "capture decode hn")

    src = sub1(src, '    print_rss("end");\n',
               "    if logits_eval {\n"
               "        eval_logits(&store, &fb, wout,\n"
               "                    le_q4rep.as_ref().unwrap(),\n"
               "                    &cap_hn, &cap_pos, &generated,\n"
               "                    &mask, &mask_bias, h, vocab, &mut acts);\n"
               "    }\n"
               '    print_rss("end");\n',
               "eval call")

    header = ("// perf-logits: engine-v12 + --logits-eval "
              "(generated by transform.py, do not edit)\n")
    open(OUT, "w").write(header + src)
    print(f"wrote {OUT} ({len(src.splitlines())} lines + body)")


if __name__ == "__main__":
    main()
