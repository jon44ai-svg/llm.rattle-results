#!/usr/bin/env python3
"""qa-thinkfix: copy engine-v12/engine.rt -> ./engine.rt with ONLY the
sampler-mask fix from ../qa-fix/README.md section 3.

Bug: generatable() allowed only KIND_NORMAL/KIND_UNKNOWN plus the two
stop ids (151645 im_end, 151643 endoftext). <think>=151667 and
</think>=151668 are KIND_USER_DEFINED (4), so in --think mode the model
could never generate them (intdot plain argmax picked 151667 by ~9
logits; v12 picked the next generatable token).

Fix: thread tok.think_start / tok.think_end into build_mask /
generatable alongside the stops. No other user-defined/control id is
unmasked (im_start 151644 etc. stay masked). build_mask feeds both
greedy paths (mask_bias -> argmax_masked_simd) and the top5/candidate
paths (mask[i] checks), so this one change covers all sampling.

Anchor-asserted: every replacement must match exactly once.
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "engine-v12" / "engine.rt"
DST = HERE / "engine.rt"

PATCHES = [
    (
        """/// Generatable = normal/unknown, plus the two stop ids. PAD /
/// unused / other control / user-defined ids are masked out, as
/// are ids at or beyond the tokenizer vocab.
fn generatable(kind: &[u8], id: usize, stop_a: usize,
               stop_b: usize) -> bool {
    if id == stop_a || id == stop_b {
        return true;
    }""",
        """/// Generatable = normal/unknown, plus the two stop ids and the
/// think pair (<think>/</think>, kind=user-defined but the model
/// must generate them in thinking mode). PAD / unused / other
/// control / other user-defined ids are masked out, as are ids
/// at or beyond the tokenizer vocab.
fn generatable(kind: &[u8], id: usize, stop_a: usize,
               stop_b: usize, think_start: usize,
               think_end: usize) -> bool {
    if id == stop_a || id == stop_b
        || id == think_start || id == think_end {
        return true;
    }""",
    ),
    (
        """fn build_mask(kind: &[u8], vocab: usize, stop_a: usize,
              stop_b: usize) -> Vec<u8> {
    let mut mask: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < vocab {
        mask.push(if generatable(kind, i, stop_a, stop_b) { 1 } else { 0 });""",
        """fn build_mask(kind: &[u8], vocab: usize, stop_a: usize,
              stop_b: usize, think_start: usize,
              think_end: usize) -> Vec<u8> {
    let mut mask: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < vocab {
        mask.push(if generatable(kind, i, stop_a, stop_b,
                                 think_start, think_end) { 1 } else { 0 });""",
    ),
    (
        "    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b);",
        "    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b,\n"
        "                          tok.think_start, tok.think_end);",
    ),
]


def main() -> int:
    text = SRC.read_text()
    src_sha = hashlib.sha256(text.encode()).hexdigest()
    for i, (old, new) in enumerate(PATCHES):
        n = text.count(old)
        if n != 1:
            print(f"FAIL patch {i}: anchor count={n}, expected 1")
            return 1
        text = text.replace(old, new)
    DST.write_text(text)
    dst_sha = hashlib.sha256(text.encode()).hexdigest()
    print(f"src {SRC} sha256={src_sha} lines={SRC.read_text().count(chr(10))}")
    print(f"dst {DST} sha256={dst_sha} lines={text.count(chr(10))}")
    print(f"patches applied: {len(PATCHES)} (mask only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
