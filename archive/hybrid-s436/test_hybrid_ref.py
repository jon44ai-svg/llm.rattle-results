"""s436 checks H1-H7 (README hypotheses). Run: python3 -I test_hybrid_ref.py
Pure stdlib, synthetic inputs only, no download. [VM t1] correctness only.
"""
import math
import sys
from fractions import Fraction

sys.path.insert(0, ".")
from hybrid_ref import (HybridConfig, LinearLayerState, apply_output_gate,
                        conv_exact, delta_step, delta_step_exact, imrope,
                        linear_layer_sequence, linear_layer_step, sigmoid,
                        silu, split_q_gate)

_seed = 123456789


def rnd(scale=1.0):
    global _seed
    _seed = (1103515245 * _seed + 12345) % (2 ** 31)
    return ((_seed / 2 ** 31) * 2.0 - 1.0) * scale


def mat(out_n, in_n, scale=0.3):
    return [[rnd(scale) for _ in range(in_n)] for _ in range(out_n)]


def vec(n, scale=1.0):
    return [rnd(scale) for _ in range(n)]


fails = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        fails.append(name)


# small synthetic geometry
HID = 16
cfg = HybridConfig(n_layer=8, full_attention_interval=4, nk=2, nv=4,
                   dk=8, dv=8, conv_k=4, head_dim=32, rotary_dim=16,
                   rope_sections=(3, 3, 2))
weights = {
    "attn_norm": [1.0 + rnd(0.1) for _ in range(HID)],
    "attn_qkv": mat(cfg.conv_dim, HID),
    "attn_gate": mat(cfg.nv * cfg.dv, HID),
    "ssm_conv1d": mat(cfg.conv_dim, cfg.conv_k, 0.5),
    "ssm_alpha": mat(cfg.nv, HID),
    "ssm_beta": mat(cfg.nv, HID),
    "ssm_a": [-abs(rnd(1.0)) - 0.1 for _ in range(cfg.nv)],  # -exp(A_log) form
    "ssm_dt_bias": vec(cfg.nv, 0.5),
    "ssm_norm": [1.0 + rnd(0.1) for _ in range(cfg.dv)],
    "ssm_out": mat(HID, cfg.nv * cfg.dv),
}
xs = [vec(HID) for _ in range(37)]

# schedule sanity (design): interval 4 over 8 layers -> full at 3,7
sched = [cfg.is_recurrent(i) for i in range(8)]
check("schedule", sched == [True, True, True, False, True, True, True, False],
      f"recurrent={sched}")

# H1 prefill == decode bitwise
outs_seq, st_seq = linear_layer_sequence(cfg, weights, xs)
st_dec = LinearLayerState(cfg)
outs_dec = [linear_layer_step(cfg, weights, st_dec, x) for x in xs]
max_diff = max(abs(a - b) for oa, ob in zip(outs_seq, outs_dec)
               for a, b in zip(oa, ob))
state_diff = max(abs(a - b)
                 for ha, hb in zip(st_seq.state, st_dec.state)
                 for ra, rb in zip(ha, hb) for a, b in zip(ra, rb))
win_diff = max(abs(a - b) for ra, rb in zip(st_seq.window, st_dec.window)
               for a, b in zip(ra, rb))
check("H1", max_diff == 0.0 and state_diff == 0.0 and win_diff == 0.0,
      f"out/state/window max abs diff = {max_diff}/{state_diff}/{win_diff} "
      f"over {len(xs)} tokens [VM t1]")

# snapshot/restore: copying both window+state continues identically;
# copying state only must diverge (design warning in README)
import copy
st_a = LinearLayerState(cfg)
for x in xs[:10]:
    linear_layer_step(cfg, weights, st_a, x)
st_b = copy.deepcopy(st_a)
st_c = copy.deepcopy(st_a)
st_c.window = [[0.0] * cfg.conv_dim for _ in range(cfg.conv_k - 1)]
oa = [linear_layer_step(cfg, weights, st_a, x) for x in xs[10:20]]
ob = [linear_layer_step(cfg, weights, st_b, x) for x in xs[10:20]]
oc = [linear_layer_step(cfg, weights, st_c, x) for x in xs[10:20]]
d_full = max(abs(a - b) for u, v in zip(oa, ob) for a, b in zip(u, v))
d_state_only = max(abs(a - b) for u, v in zip(oa, oc) for a, b in zip(u, v))
check("snapshot", d_full == 0.0 and d_state_only > 1e-6,
      f"full-copy diff={d_full}, state-only-copy diff={d_state_only:.3e}")

# H2 exact rational core vs float64
dk = dv = 4
k_f = [Fraction(1, 3), Fraction(-2, 5), Fraction(3, 7), Fraction(1, 2)]
v_f = [Fraction(2, 3), Fraction(-1, 4), Fraction(5, 6), Fraction(-3, 8)]
beta_f, decay_f = Fraction(3, 10), Fraction(4, 5)
s_exact = [[Fraction(i - j, 9) for j in range(dv)] for i in range(dk)]
s_float = [[[float(v) for v in row] for row in s_exact]]  # [nv=1][dk][dv]
for _ in range(5):
    delta_step_exact(s_exact, k_f, v_f, beta_f, decay_f)
    delta_step(s_float, [[float(v) for v in k_f]], [[float(v) for v in k_f]],
               [[float(v) for v in v_f]], [float(beta_f)], [float(decay_f)])
rel = max(abs(float(s_exact[i][j]) - s_float[0][i][j]) /
          max(1e-30, abs(float(s_exact[i][j])))
          for i in range(dk) for j in range(dv))
rows_f = [[Fraction(c - j, 7) for c in range(3)] for j in range(4)]
w_f = [[Fraction(c + 2 * j, 11) for j in range(4)] for c in range(3)]
conv_e = conv_exact(rows_f, w_f)
conv_fl = [sum(float(rows_f[j][c]) * float(w_f[c][j]) for j in range(4))
           for c in range(3)]
rel_conv = max(abs(float(conv_e[c]) - conv_fl[c]) /
               max(1e-30, abs(float(conv_e[c]))) for c in range(3))
check("H2", rel < 1e-12 and rel_conv < 1e-12,
      f"delta rel err={rel:.3e}, conv rel err={rel_conv:.3e} [VM t1]")

# H3 beta=1 unit-k retrieval; decay=0 erasure
s = [[[0.0] * 4 for _ in range(4)]]
k_unit = [[1.0, 0.0, 0.0, 0.0]]
v_in = [[0.3, -1.2, 2.5, 0.7]]
o = delta_step(s, k_unit, k_unit, v_in, [1.0], [0.9])
err_ret = max(abs(a - b) for a, b in zip(o[0], v_in[0]))
s2 = [[[5.0] * 4 for _ in range(4)]]
o2 = delta_step(s2, k_unit, k_unit, [[0.0] * 4], [0.0], [0.0])
err_erase = max(abs(a) for a in o2[0])
check("H3", err_ret < 1e-12 and err_erase == 0.0,
      f"retrieval err={err_ret:.3e}, decay0 output max={err_erase} [VM t1]")

# H4 IMROPE: norm, tail bitwise, pos0 identity, text-only == plain RoPE
v_head = vec(cfg.head_dim)
r = imrope(v_head, (17, 3, 29), cfg)
n0 = math.sqrt(sum(a * a for a in v_head[:cfg.rotary_dim]))
n1 = math.sqrt(sum(a * a for a in r[:cfg.rotary_dim]))
tail_same = r[cfg.rotary_dim:] == v_head[cfg.rotary_dim:]
ident = imrope(v_head, (0, 0, 0), cfg) == v_head
# plain RoPE reference on the prefix, text positions equal
def plain_rope(vec_in, pos):
    out = list(vec_in)
    rd = cfg.rotary_dim
    for pair in range(rd // 2):
        ang = pos * cfg.rope_theta ** (-2.0 * pair / rd)
        c, sn = math.cos(ang), math.sin(ang)
        a, b = vec_in[2 * pair], vec_in[2 * pair + 1]
        out[2 * pair] = a * c - b * sn
        out[2 * pair + 1] = a * sn + b * c
    return out

text_same = imrope(v_head, (23, 23, 23), cfg) == plain_rope(v_head, 23)
check("H4", abs(n1 - n0) / n0 < 1e-12 and tail_same and ident and text_same,
      f"norm rel err={abs(n1-n0)/n0:.3e}, tail bitwise={tail_same}, "
      f"pos0 identity={ident}, text==RoPE bitwise={text_same} [VM t1]")

# H5 gates distinguishable; sigmoid in (0,1); silu min ~ -0.278
q_out = vec(2 * 2 * cfg.head_dim)  # n_head=2
q_heads, gate_heads = split_q_gate(q_out, 2, cfg.head_dim)
attn_o = [vec(cfg.head_dim) for _ in range(2)]
gated = apply_output_gate(attn_o, gate_heads)
sig_ok = all(0.0 < sigmoid(g) < 1.0
             for head in gate_heads for g in head)
silu_min = min(silu(-5.0 + 0.001 * i) for i in range(10001))
# swap test: silu gate instead of sigmoid on same inputs
swapped = [[a * silu(g) for a, g in zip(o, gate)]
           for o, gate in zip(attn_o, gate_heads)]
base = max(abs(a) for head in gated for a in head)
swap_diff = max(abs(a - b) for ha, hb in zip(gated, swapped)
                for a, b in zip(ha, hb)) / base
check("H5", sig_ok and abs(silu_min - (-0.2785)) < 0.01 and swap_diff > 0.10,
      f"sigmoid in (0,1)={sig_ok}, silu min={silu_min:.4f}, "
      f"gate-swap rel diff={swap_diff:.3f} [VM t1]")

# H6 state size formula vs allocation; example budget arithmetic
st = LinearLayerState(cfg)
check("H6", st.element_count() == cfg.linear_state_floats(),
      f"allocated floats={st.element_count()} formula="
      f"{cfg.linear_state_floats()} bytes={cfg.linear_state_bytes()} [VM t1]")
ex = HybridConfig(n_layer=40, nk=16, nv=32, dk=128, dv=128, conv_k=4,
                  rotary_dim=64, rope_sections=(11, 11, 10))
n_linear = sum(1 for i in range(40) if ex.is_recurrent(i))
total = n_linear * ex.linear_state_bytes()
check("H6-example", n_linear == 30 and ex.conv_dim == 8192 and
      ex.linear_state_bytes() == 2195456 and total == 65863680,
      f"example 40L interval4: linear={n_linear} conv_dim={ex.conv_dim} "
      f"per-layer={ex.linear_state_bytes()}B total={total}B "
      f"({total/1048576:.1f} MiB), metadata-dependent")

# H7 validation
bad = [
    dict(n_layer=4, nk=3, nv=8),                       # nv % nk != 0
    dict(n_layer=4, rotary_dim=16, rope_sections=(3, 3, 3)),  # sum != 8
    dict(n_layer=4, head_dim=32, rotary_dim=15,
         rope_sections=(3, 2, 2)),                     # odd rotary
    dict(n_layer=4, head_dim=32, rotary_dim=64,
         rope_sections=(11, 11, 10)),                  # rotary > head
    dict(n_layer=4, full_attention_interval=0),
    dict(n_layer=4, conv_k=0),
    dict(n_layer=4, recurrent_layers=[True, False]),   # length mismatch
]
rejected = 0
for kw in bad:
    try:
        HybridConfig(**kw)
    except ValueError:
        rejected += 1
check("H7", rejected == len(bad), f"{rejected}/{len(bad)} malformed configs "
      f"rejected [VM t1]")

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + ','.join(fails)}")
sys.exit(1 if fails else 0)
