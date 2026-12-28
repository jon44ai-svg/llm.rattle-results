#!/usr/bin/env python3
"""s424: chat-session prefix reuse prototype.

Candidate copy of shipped engine-v19-kvauto + --turn2-ids /
--turn2-gen: turn 2 runs in-process on the same KV buffers.
reuse = min(lcp(fed turn-1 tokens, turn2 ids), turn2_len-1);
chunked prefill starts at chunk_start=reuse, decode fallback
at pos=reuse. cap pre-sized to max(turn1, turn2) so KV stride
is stable across turns. See README.md design + hypotheses.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
def sub(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old)); return s.replace(old, new)
def main():
    src = open(SRC).read(); base = hashlib.sha256(src.encode()).hexdigest()
    usage = "[--kv f32|f16|auto] [--debug] [--score]"
    assert src.count(usage) == 2, ("usage", src.count(usage))
    src = src.replace(usage, usage + " [--turn2-ids CSV] [--turn2-gen N]")
    src = sub(src, "    let mut kv_auto = false; // s314: --kv auto, T=4096",
              "    let mut kv_auto = false; // s314: --kv auto, T=4096\n"
              "    let mut turn2_csv = String::new(); // s424 session turn 2\n"
              "    let mut has_turn2 = false;\n"
              "    let mut turn2_gen: usize = 0; // 0 = inherit --gen",
              "decl")
    src = sub(src, '            || arg == "--load-threads" || arg == "--kv"',
              '            || arg == "--load-threads" || arg == "--kv"\n'
              '            || arg == "--turn2-ids" || arg == "--turn2-gen"',
              "flaglist")
    src = sub(src, """            } else if arg == "--chunk" {""",
              """            } else if arg == "--turn2-ids" {
                turn2_csv = val;
                has_turn2 = true;
            } else if arg == "--turn2-gen" {
                turn2_gen = match parse_usize(&val) {
                    Some(n) if n > 0 => n,
                    _ => fail(format!("bad --turn2-gen \\"{}\\"", val)),
                };
            } else if arg == "--chunk" {""",
              "parse")
    src = sub(src, "    if load_threads == 0 {",
              "    if has_turn2 && score {\n"
              "        fail(\"--turn2-ids with --score unsupported\".to_string());\n"
              "    }\n"
              "    if turn2_gen == 0 { turn2_gen = gen_count; }\n"
              "    if load_threads == 0 {",
              "guards")
    src = sub(src, """    if score { gen_count = 1; }
    let cap = prompt.len() + gen_count;""",
              """    // s424: parse turn-2 ids before cap so KV stride is
    // sized once for both turns.
    let mut turn2_prompt: Vec<usize> = Vec::new();
    if has_turn2 {
        let bytes = turn2_csv.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i <= bytes.len() {
            if i == bytes.len() || bytes[i] == b',' {
                match parse_usize(&turn2_csv[start..i]) {
                    Some(t) => turn2_prompt.push(t),
                    None => fail(format!("bad turn2 token in \\"{}\\"",
                                         turn2_csv)),
                }
                start = i + 1;
            }
            i += 1;
        }
        if turn2_prompt.is_empty() {
            fail("empty turn2 prompt".to_string());
        }
        if cfg.add_bos {
            if let Some(bos) = cfg.bos {
                if turn2_prompt[0] != bos as usize {
                    turn2_prompt.insert(0, bos as usize);
                }
            }
        }
    }
    if score { gen_count = 1; }
    let mut cap = prompt.len() + gen_count;
    if has_turn2 && turn2_prompt.len() + turn2_gen > cap {
        cap = turn2_prompt.len() + turn2_gen;
    }""",
              "turn2cap")
    src = sub(src, """    let mut generated: Vec<usize> = Vec::new();
    let mut checksum: f64 = 0.0;
    let mut score_nll: f64 = 0.0;
    let mut score_n: usize = 0;
    let mut score_top1: usize = 0;
    let mut pos = 0;
    let mut tok_id = prompt[0];
    let t_all = Instant::now();
    let mut prefill_ns: u128 = 0;
    let mut decode_ns: u128 = 0;
    let mut decode_steps: usize = 0;""",
              """    let mut generated: Vec<usize> = Vec::new();
    let mut checksum: f64 = 0.0;
    let mut score_nll: f64 = 0.0;
    let mut score_n: usize = 0;
    let mut score_top1: usize = 0;
    let mut pos = 0;
    let mut tok_id = prompt[0];
    let mut t_all = Instant::now();
    let mut prefill_ns: u128 = 0;
    let mut decode_ns: u128 = 0;
    let mut decode_steps: usize = 0;
    // s424: turn loop. reuse_len = KV positions already valid
    // for the current prompt prefix; 0 on turn 1 / no match.
    let mut turn: usize = 0;
    let mut reuse_len: usize = 0;
    loop {
    generated = Vec::new();
    checksum = 0.0;
    score_nll = 0.0;
    score_n = 0;
    score_top1 = 0;
    pos = reuse_len;
    tok_id = prompt[reuse_len];
    t_all = Instant::now();
    prefill_ns = 0;
    decode_ns = 0;
    decode_steps = 0;
    qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };""",
              "turnloop")
    src = sub(src, "        let mut chunk_start = 0usize;",
              "        let mut chunk_start = reuse_len; // s424 suffix only",
              "chunkstart")
    src = sub(src, """    let mut i = 0;
    while i < generated.len() {
        println!("gen {} {}", i, generated[i]);""",
              """    // s424: per-turn report, then switch to turn 2 on the
    // same KV buffers or finish.
    {
        let mut gen_csv = String::new();
        let mut gi = 0;
        while gi < generated.len() {
            if gi > 0 { gen_csv.push(','); }
            gen_csv.push_str(&format!("{}", generated[gi]));
            gi += 1;
        }
        println!("turn {} reuse={} suffix={} prompt_len={} \\
                  prefill_ms={:.1} decode_ms={:.1} gen_ids={}",
                 turn, reuse_len, prompt.len() - reuse_len,
                 prompt.len(), prefill_ns as f64 / 1.0e6,
                 decode_ns as f64 / 1.0e6, gen_csv);
    }
    if turn == 0 && has_turn2 {
        // Fed tokens: KV positions 0..pos. Final sampled token
        // was not fed, so it is not part of the session prefix.
        let mut session: Vec<usize> = prompt.clone();
        if pos > prompt.len() {
            let mut gi = 0;
            while gi < pos - prompt.len() {
                session.push(generated[gi]);
                gi += 1;
            }
        }
        let mut lcp = 0;
        while lcp < session.len() && lcp < turn2_prompt.len()
            && session[lcp] == turn2_prompt[lcp] {
            lcp += 1;
        }
        reuse_len = lcp;
        if reuse_len > turn2_prompt.len() - 1 {
            reuse_len = turn2_prompt.len() - 1;
        }
        println!("session fed={} lcp={} reuse_next={}",
                 session.len(), lcp, reuse_len);
        prompt = turn2_prompt.clone();
        gen_count = turn2_gen;
        turn = 1;
        continue;
    }
    break;
    } // s424 turn loop
    let mut i = 0;
    while i < generated.len() {
        println!("gen {} {}", i, generated[i]);""",
              "turnend")
    src = sub(src, """             prompt.len(), prefill_s,
             prompt.len() as f64 / prefill_s,""",
              """             prompt.len() - reuse_len, prefill_s,
             (prompt.len() - reuse_len) as f64 / prefill_s,""",
              "timing")
    src = sub(src, "                 / (prompt.len() + decode_steps) as f64,",
              "                 / ((prompt.len() - reuse_len) + decode_steps) as f64,",
              "quantdenom")
    open(OUT, "w").write(src)
    print(f"s424: base {base[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{src.count(chr(10))} lines")
if __name__ == "__main__":
    main()
