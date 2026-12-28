#!/usr/bin/env python3
"""s143 fused-QKV ceiling arithmetic. Inputs cited in README.md:
profile2 shares [VM t1], s118 L1 triad 227.02 GB/s [VM t1],
engine-v17 shapes/layouts. No bench: this bounds what fusion
could remove."""
L = 28                      # layers
# decode weight bytes/step, repacked layouts (Q4 nib64 152 B/block,
# Q6 r32 276 B/block; Q 2048x1024, K/V 1024x1024, V half Q6)
q = L * 2048 * 4 * 152
k = L * 1024 * 4 * 152
v = 14 * 1024 * 4 * 152 + 14 * 1024 * 4 * 276
print(f"repacked QKV MB/step Q={q/1e6:.2f} K={k/1e6:.2f} "
      f"V={v/1e6:.2f} total={(q+k+v)/1e6:.2f}")
# shared quantized activation: 4 Q8K blocks (f32 d + 256 i8 + 16 i16)
acts = 4 * (4 + 256 + 32)
groups = 2048 // 64 + 1024 // 64 + 1024 // 64   # row-groups/layer
reread_us = groups * acts / 227.02e9 * 1e6      # all from L1
mv_qkv_us_layer = (2.814 + 1.474 + 1.404) / L * 1000  # profile2
print(f"acts={acts} B, act re-read={groups*acts/1e3:.1f} KB/layer "
      f"= {reread_us:.2f} us/layer at L1 triad [VM t1]")
print(f"mv_q+mv_k+mv_v = {mv_qkv_us_layer:.0f} us/layer (profile2) "
      f"-> act re-read ceiling {100*reread_us/mv_qkv_us_layer:.2f}% of QKV, "
      f"{100*reread_us*L/33333:.3f}% of a 33.3 ms decode step")
print(f"profile2 shares: decode QKV {8.44+4.42+4.21:.2f}%, "
      f"prefill QKV {9.94+4.85+5.94:.2f}% (MACs+weight bytes, "
      f"not removable by fusion)")
