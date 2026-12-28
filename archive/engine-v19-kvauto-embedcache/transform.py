#!/usr/bin/env python3
"""s576: shipped kvauto + LRU-64 embed row cache (bundle form
of s477 priced-null). Anchor-asserted; embed_any unchanged,
wrapper + 2 call sites + allocation + counters line only."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

WRAPPER = '''
/// s576 embed cache bundle: LRU-64 dequantized f32 rows,
/// shared prefill -> decode. Exact: a hit copies the exact
/// f32 row embed_any produced on the miss that filled the
/// slot; tag is the full token id; weights immutable after
/// load and there is one emb tensor per process, so no
/// invalidation. Width guard: only rows of width h are
/// served/filled, anything else bypasses to embed_any.
struct EmbedCache {
    h: usize,
    tags: Vec<i64>, // token id per slot, -1 = empty
    ages: Vec<u64>, // last-use tick per slot
    rows: Vec<f32>, // 64 * h
    tick: u64,
    hits: u64,
    misses: u64,
}

fn embed_cache_new(h: usize) -> EmbedCache {
    let mut tags: Vec<i64> = Vec::new();
    let mut ages: Vec<u64> = Vec::new();
    let mut s = 0;
    while s < 64 {
        tags.push(-1);
        ages.push(0);
        s += 1;
    }
    EmbedCache {
        h: h,
        tags: tags,
        ages: ages,
        rows: vec![0.0f32; 64 * h],
        tick: 0,
        hits: 0,
        misses: 0,
    }
}

fn embed_cached(cache: &mut EmbedCache, store: &RepStore,
                fb: &[Vec<u8>], emb: Weight, tok: usize,
                x: &mut [f32]) {
    if x.len() != cache.h {
        embed_any(store, fb, emb, tok, x);
        return;
    }
    cache.tick += 1;
    let mut s = 0;
    while s < 64 {
        if cache.tags[s] == tok as i64 {
            cache.ages[s] = cache.tick;
            cache.hits += 1;
            let mut i = 0;
            while i < cache.h {
                x[i] = cache.rows[s * cache.h + i];
                i += 1;
            }
            return;
        }
        s += 1;
    }
    cache.misses += 1;
    embed_any(store, fb, emb, tok, x);
    // Evict least-recently-used slot (empty slots have age 0
    // and tick starts at 1, so they fill first).
    let mut victim = 0;
    s = 1;
    while s < 64 {
        if cache.ages[s] < cache.ages[victim] {
            victim = s;
        }
        s += 1;
    }
    cache.tags[victim] = tok as i64;
    cache.ages[victim] = cache.tick;
    let mut i = 0;
    while i < cache.h {
        cache.rows[victim * cache.h + i] = x[i];
        i += 1;
    }
}

'''

def sub(src, old, new, label):
    n = src.count(old)
    assert n == 1, (label, n)
    return src.replace(old, new)

def main():
    src = open(SRC).read()
    src = sub(src,
              "\n// ---------- engine-v2: streaming tensor load ----------",
              WRAPPER + "// ---------- engine-v2: streaming tensor load ----------",
              "wrapper anchor")
    src = sub(src,
              "    let mut x = vec![0.0f32; h];",
              "    let mut x = vec![0.0f32; h];\n"
              "    let mut embed_cache = embed_cache_new(h);",
              "alloc anchor")
    src = sub(src,
              "                embed_any(&store, &fb, emb, tok_c,\n"
              "                          &mut xc[t * h..(t + 1) * h]);",
              "                embed_cached(&mut embed_cache, &store, &fb, emb,\n"
              "                             tok_c,\n"
              "                             &mut xc[t * h..(t + 1) * h]);",
              "prefill call anchor")
    src = sub(src,
              "        embed_any(&store, &fb, emb, tok_id, &mut x);",
              "        embed_cached(&mut embed_cache, &store, &fb, emb,\n"
              "                     tok_id, &mut x);",
              "decode call anchor")
    src = sub(src,
              '    println!("done gen={}", generated.len());',
              '    println!("embedcache hits={} misses={}",\n'
              '             embed_cache.hits, embed_cache.misses);\n'
              '    println!("done gen={}", generated.len());',
              "counters anchor")
    open(OUT, "w").write(src)
    print("wrote", OUT, len(src))

if __name__ == "__main__":
    main()
