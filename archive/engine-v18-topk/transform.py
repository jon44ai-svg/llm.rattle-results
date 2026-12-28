#!/usr/bin/env python3
"""engine-v18-topk = engine-v17 + s182 threshold-select top-k.

Integrates perf-topk (s154) threshold-select into sample_token:
temp > 0 with 0 < top_k <= 256 selects the exact top-k in one
masked scan (sort first k generatable, then strict-> insertion
against the cached k-th value; ties keep ascending id) instead
of collecting ~151.6k candidates and merge-sorting all of them
to keep k. Order contract unchanged (descending logit, ties by
ascending id), and the softmax denom / seeded RNG / cumulative
walk are untouched, so seeded ids are identical to v17.

want_top5 on this path selects max(top_k, 5) and fills top5
from the selection, dropping the separate top-5 scan. Greedy,
temp > 0 with top_k == 0 (full softmax), and top_k > 256
(unmeasured large-k; threshold worst case is O(N*k) shifts)
keep the v17 paths byte-for-byte. If generatable count <= k
the selection degenerates to sort-all, same as v17.

Gate: zero simplify notes, greedy gen_sha 6f9867799d6f,
seeded temp/top-k ids identical to v17, Paris.
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

SELECT = '''/// s182: threshold-select exact top-k (perf-topk s154).
/// Fills cand_id/cand_val with the k highest generatable
/// logits, descending, ties by ascending id -- the same order
/// collect-all + sort_cand_desc + truncate produced. Sorts
/// the first k generatable (stable insertion, ids scanned
/// ascending), then one masked scan inserting only on strict
/// > against the cached k-th value, so earlier ids keep tie
/// priority and the common case is one compare per logit.
/// Fewer than k generatable: cand holds all of them, sorted.
/// Assumes finite generatable logits (real matvec output).
fn select_topk_masked(logits: &[f32], mask: &[u8], k: usize,
                      cand_id: &mut Vec<usize>,
                      cand_val: &mut Vec<f32>) {
    cand_id.clear();
    cand_val.clear();
    let mut i = 0;
    while cand_id.len() < k && i < logits.len() {
        if mask[i] != 0 {
            cand_id.push(i);
            cand_val.push(logits[i]);
        }
        i += 1;
    }
    let mut a = 1;
    while a < cand_id.len() {
        let id = cand_id[a];
        let v = cand_val[a];
        let mut pos = a;
        while pos > 0 && v > cand_val[pos - 1] {
            cand_id[pos] = cand_id[pos - 1];
            cand_val[pos] = cand_val[pos - 1];
            pos -= 1;
        }
        cand_id[pos] = id;
        cand_val[pos] = v;
        a += 1;
    }
    if cand_id.len() < k {
        return;
    }
    let mut thresh = cand_val[k - 1];
    while i < logits.len() {
        if mask[i] != 0 && logits[i] > thresh {
            let v = logits[i];
            let mut pos = k - 1;
            while pos > 0 && v > cand_val[pos - 1] {
                cand_id[pos] = cand_id[pos - 1];
                cand_val[pos] = cand_val[pos - 1];
                pos -= 1;
            }
            cand_id[pos] = i;
            cand_val[pos] = v;
            thresh = cand_val[k - 1];
        }
        i += 1;
    }
}

'''


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(SRC).read()
    src = sub1(src, "// Engine-v17: engine-v15 + decode attention GQA",
               "// Engine-v18-topk: engine-v17 + s182 threshold-\n"
               "// select top-k in sample_token (perf-topk s154;\n"
               "// temp>0, 0<top_k<=256; seeded ids identical).\n"
               "// Base:\n"
               "// Engine-v17: engine-v15 + decode attention GQA",
               "header")
    assert src.count("engine_v17") == 2
    src = src.replace("engine_v17", "engine_v18topk")
    src = sub1(src, 'println!("v17 attn={}',
               'println!("v18-topk attn={}', "banner")
    src = sub1(src, "/// Masked top-5 (for the log",
               SELECT + "/// Masked top-5 (for the log",
               "select fn")
    # Skip the separate top-5 scan when threshold-select will
    # fill top5 from its selection (max(top_k, 5)).
    src = sub1(src, """    let mut i = 0;
    while want_top5 && i < logits.len() {""",
               """    let use_topk = temp > 0.0 && top_k > 0 && top_k <= 256;
    let mut i = 0;
    while want_top5 && !use_topk && i < logits.len() {""",
               "top5 scan gate")
    # Replace collect-all + full sort + truncate with the
    # threshold-select branch; full path kept for top_k == 0
    # and top_k > 256.
    src = sub1(src, """    cand_id.clear();
    cand_val.clear();
    i = 0;
    while i < logits.len() {
        if mask[i] != 0 {
            cand_id.push(i);
            cand_val.push(logits[i]);
        }
        i += 1;
    }
    sort_cand_desc(cand_id, cand_val);
    let mut m = cand_id.len();
    if top_k > 0 && top_k < m {
        m = top_k;
    }""",
               """    let mut m = 0;
    if use_topk {
        let sel_k = if want_top5 && top_k < 5 { 5 } else { top_k };
        select_topk_masked(logits, mask, sel_k, cand_id, cand_val);
        if want_top5 {
            let mut s2 = 0;
            while s2 < 5 && s2 < cand_id.len() {
                top_id[s2] = cand_id[s2];
                top_val[s2] = cand_val[s2];
                s2 += 1;
            }
        }
        m = cand_id.len();
        if top_k < m {
            m = top_k;
        }
    } else {
        cand_id.clear();
        cand_val.clear();
        i = 0;
        while i < logits.len() {
            if mask[i] != 0 {
                cand_id.push(i);
                cand_val.push(logits[i]);
            }
            i += 1;
        }
        sort_cand_desc(cand_id, cand_val);
        m = cand_id.len();
        if top_k > 0 && top_k < m {
            m = top_k;
        }
    }""",
               "select branch")
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines "
          f"sha256 {hashlib.sha256(src.encode()).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
