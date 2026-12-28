#!/usr/bin/env python3
"""s501: KV prefix reuse engine candidate (generalized s424).

Candidate copy of shipped engine-v19-kvauto + --session-ids
"ids;ids;..." / --session-gens "g,g": turns 2..N run
in-process on the same KV buffers. Per switch,
reuse = min(lcp(fed tokens, next prompt), next_len-1);
chunked prefill starts at chunk_start=reuse, decode fallback
at pos=reuse. cap pre-sized to max turn so KV stride is
stable across turns. See README.md design + hypotheses.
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
    src = src.replace(usage, usage +
                      " [--session-ids IDS;IDS] [--session-gens G,G]")
    src = sub(src, "    let mut kv_auto = false; // s314: --kv auto, T=4096",
              "    let mut kv_auto = false; // s314: --kv auto, T=4096\n"
              "    let mut session_csv = String::new(); // s501 turns 2..N\n"
              "    let mut has_session = false;\n"
              "    let mut session_gens_csv = String::new();",
              "decl")
    src = sub(src, '            || arg == "--load-threads" || arg == "--kv"',
              '            || arg == "--load-threads" || arg == "--kv"\n'
              '            || arg == "--session-ids" || arg == "--session-gens"',
              "flaglist")
    src = sub(src, """            } else if arg == "--chunk" {""",
              """            } else if arg == "--session-ids" {
                session_csv = val;
                has_session = true;
            } else if arg == "--session-gens" {
                session_gens_csv = val;
            } else if arg == "--chunk" {""",
              "parse")
    src = sub(src, "    if load_threads == 0 {",
              "    if has_session && score {\n"
              "        fail(\"--session-ids with --score unsupported\".to_string());\n"
              "    }\n"
              "    if load_threads == 0 {",
              "guards")
    src = sub(src, """    if score { gen_count = 1; }
    let cap = prompt.len() + gen_count;""",
              """    // s501: parse session turns before cap so KV stride is
    // sized once for every turn.
    let mut session_prompts: Vec<Vec<usize>> = Vec::new();
    let mut session_gens: Vec<usize> = Vec::new();
    if has_session {
        let bytes = session_csv.as_bytes();
        let mut cur: Vec<usize> = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i <= bytes.len() {
            if i == bytes.len() || bytes[i] == b',' || bytes[i] == b';' {
                match parse_usize(&session_csv[start..i]) {
                    Some(t) => cur.push(t),
                    None => fail(format!("bad session token in \\"{}\\"",
                                         session_csv)),
                }
                if i < bytes.len() && bytes[i] == b';' {
                    if cur.is_empty() {
                        fail("empty session turn".to_string());
                    }
                    session_prompts.push(cur);
                    cur = Vec::new();
                }
                start = i + 1;
            }
            i += 1;
        }
        if cur.is_empty() {
            fail("empty session turn".to_string());
        }
        session_prompts.push(cur);
        let mut ti = 0;
        while ti < session_prompts.len() {
            if cfg.add_bos {
                if let Some(bos) = cfg.bos {
                    if session_prompts[ti][0] != bos as usize {
                        session_prompts[ti].insert(0, bos as usize);
                    }
                }
            }
            ti += 1;
        }
        if session_gens_csv.len() > 0 {
            let gb = session_gens_csv.as_bytes();
            let mut gs = 0;
            let mut gi = 0;
            while gi <= gb.len() {
                if gi == gb.len() || gb[gi] == b',' {
                    match parse_usize(&session_gens_csv[gs..gi]) {
                        Some(n) if n > 0 => session_gens.push(n),
                        _ => fail(format!("bad --session-gens \\"{}\\"",
                                          session_gens_csv)),
                    }
                    gs = gi + 1;
                }
                gi += 1;
            }
            if session_gens.len() != session_prompts.len() {
                fail(format!("--session-gens count {} != session turns {}",
                             session_gens.len(), session_prompts.len()));
            }
        } else {
            let mut ti2 = 0;
            while ti2 < session_prompts.len() {
                session_gens.push(gen_count);
                ti2 += 1;
            }
        }
    }
    if score { gen_count = 1; }
    let mut cap = prompt.len() + gen_count;
    {
        let mut ti = 0;
        while ti < session_prompts.len() {
            let need = session_prompts[ti].len() + session_gens[ti];
            if need > cap { cap = need; }
            ti += 1;
        }
    }""",
              "sessioncap")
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
    // s501: turn loop. reuse_len = KV positions already valid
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
              "        let mut chunk_start = reuse_len; // s501 suffix only",
              "chunkstart")
    src = sub(src, """    let mut i = 0;
    while i < generated.len() {
        println!("gen {} {}", i, generated[i]);""",
              """    // s501: per-turn report, then switch to the next turn
    // on the same KV buffers or finish.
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
    if turn < session_prompts.len() {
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
        let next_prompt = session_prompts[turn].clone();
        let mut lcp = 0;
        while lcp < session.len() && lcp < next_prompt.len()
            && session[lcp] == next_prompt[lcp] {
            lcp += 1;
        }
        reuse_len = lcp;
        if reuse_len > next_prompt.len() - 1 {
            reuse_len = next_prompt.len() - 1;
        }
        println!("session fed={} lcp={} reuse_next={}",
                 session.len(), lcp, reuse_len);
        prompt = next_prompt;
        gen_count = session_gens[turn];
        turn += 1;
        continue;
    }
    break;
    } // s501 turn loop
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
    print(f"s501: base {base[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{src.count(chr(10))} lines")
if __name__ == "__main__":
    main()
