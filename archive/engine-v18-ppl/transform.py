#!/usr/bin/env python3
"""engine-v18-ppl = engine-v17 + `--score` teacher-forced NLL (s83).

Gap (kanban s83 note): engine-v17 has no scoring mode; with
--debug it prints masked top-5 logits only, so corpus perplexity
is impossible from its output (target token usually outside
top-5, and no logsumexp is printed).

Minimal patch, anchor-asserted, generation path untouched:
- `--score` flag; forces gen_count=1 and disables batched
  prefill (can_batch=false) so every prompt position goes
  through the per-token decode loop.
- need_logits at every position; after the existing wout
  matvec, if pos+1 < prompt.len(), compute full-vocab
  (UNMASKED, llama-perplexity-style) logsumexp in f32 and
  nll = lse - logits[prompt[pos+1]]; accumulate f64 sum,
  count, top1 hits; print one `score` line per token.
- Final `ppl` summary line: tokens_scored, mean_nll,
  ppl=exp(mean_nll), top1 rate.
No arithmetic change when --score is absent (gate: Paris text
+ pp128 gen_sha 6f9867799d6f unchanged, see README).
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new)


src = open(V17).read()

src = sub1(src, "[--attn simd|w|exact] [--debug]\n",
           "[--attn simd|w|exact] [--debug] [--score]\n", "usage comment")
src = sub1(src, "[--attn simd|w|exact] [--debug] [prompt_csv] [gen]\");",
           "[--attn simd|w|exact] [--debug] [--score] [prompt_csv] [gen]\");",
           "usage eprintln")
src = sub1(src, "    let mut debug = false; // top5 + checksum in the timed loop\n",
           "    let mut debug = false; // top5 + checksum in the timed loop\n"
           "    let mut score = false; // s83 teacher-forced NLL over prompt\n",
           "score var")
src = sub1(src, """        } else if arg == "--debug" {
            debug = true;
""",
           """        } else if arg == "--debug" {
            debug = true;
        } else if arg == "--score" {
            score = true;
""", "score flag")
src = sub1(src, "    let cap = prompt.len() + gen_count;\n",
           "    if score { gen_count = 1; }\n"
           "    let cap = prompt.len() + gen_count;\n", "gen_count=1")
src = sub1(src, "    let mut checksum: f64 = 0.0;\n",
           "    let mut checksum: f64 = 0.0;\n"
           "    let mut score_nll: f64 = 0.0;\n"
           "    let mut score_n: usize = 0;\n"
           "    let mut score_top1: usize = 0;\n", "accumulators")
src = sub1(src,
           "    let can_batch = h % 256 == 0 && (nq * d) % 256 == 0 && ffn % 256 == 0;\n",
           "    let can_batch = !score && h % 256 == 0 && (nq * d) % 256 == 0 && ffn % 256 == 0;\n",
           "no batched prefill when scoring")
src = sub1(src, "        let need_logits = pos + 1 >= prompt.len();\n",
           "        let need_logits = score || pos + 1 >= prompt.len();\n",
           "logits every position")
src = sub1(src,
           "            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);\n",
           """            matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);
            if score && pos + 1 < prompt.len() {
                // s83: full-vocab unmasked logsumexp (f32), NLL of
                // the actual next prompt token (teacher forcing).
                let target = prompt[pos + 1];
                let mut mx = logits[0];
                let mut am = 0usize;
                let mut i = 1;
                while i < vocab {
                    if logits[i] > mx { mx = logits[i]; am = i; }
                    i += 1;
                }
                let mut denom = 0.0f32;
                i = 0;
                while i < vocab {
                    denom += (logits[i] - mx).exp();
                    i += 1;
                }
                let nll = mx + denom.ln() - logits[target];
                score_nll += nll as f64;
                score_n += 1;
                if am == target { score_top1 += 1; }
                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
            }
""", "score block")
src = sub1(src, "    println!(\"done gen={}\", generated.len());\n",
           """    if score && score_n > 0 {
        let mean_nll = score_nll / (score_n as f64);
        println!("ppl tokens_scored={} mean_nll={:.6} ppl={:.4} top1={}/{}",
                 score_n, mean_nll, (mean_nll as f32).exp(),
                 score_top1, score_n);
    }
    println!("done gen={}", generated.len());
""", "ppl summary")

open(OUT, "w").write(src)
print(f"engine.rt {len(src.splitlines())} lines "
      f"sha256={hashlib.sha256(src.encode()).hexdigest()}")
