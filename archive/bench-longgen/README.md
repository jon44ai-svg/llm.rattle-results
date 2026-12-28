# bench-longgen — whole-model minutes-long speed gate (s432)

Rank 29 rule: a speed counts only on a full generate. Gate:
one shipped-engine generate with wall >= 120 s, labelled
tok/s, same-ids prefix identity vs a shorter run, [VM t1],
hypotheses committed before any run in this dir.

Engine: shipped `engine-v19-kvauto`, reused binary
`/tmp/bench6/engine_v19kvauto` (870,416 B, sha256
`c2a52b298823…a0e`, size matches engine-v19-kvauto README;
no rebuild, no promotion). Model Qwen3-0.6B Q4_K_M
sha256 `ac2d97712095…24a` (re-verified before writing
this). All runs `taskset -c 3` [VM t1], greedy temp 0,
`--prefill repack --chunk 64` (repack, not fair6
orig-drop: orig-drop peak RSS ~873 MB at cap256 from its
arena; repack peak ~455 MB + KV. Prefill is <2% of the
long wall; decode weights/path are the same repacked
tensors. Prefill tok/s here is therefore NOT compared to
fair6 orig-drop numbers).

## Why not simply pp128 + gen4096 as the gate arm

Two measured facts: (1) EOS stops generation — the JS/TS
think prompt at gen1024 stopped at gen=532
(`qa-thinkfix/q3_js_ts_think1024.txt`), and pp128 is that
question repeated with empty think, so pp128/gen4096 is
expected to EOS-truncate far below 120 s. It is still run
(arm L2) to measure that, not assumed. (2) KV memory:
f32 KV is 224 KiB/token of cap, so pp128+gen4096 f32
cap4224 = 925 MiB KV alone, on a VM with MemAvailable
fluctuating ~0.5–0.9 GiB under sibling workers — OOM/swap
risk that would also invalidate the speed. The shipped
answer to exactly this is `--kv auto` (s314, promoted
B+): cap >= 4096 resolves f16, halving KV to
112 KiB/token (cap4224 = 462 MiB). So long arms use
`--kv auto`; that changes numerics vs f32 (f16 pp128
gen128 pin `4a9dee8c4031` vs f32 `6f9867799d6f`, s149
divergence ~gen idx 17) and is labelled as such — this
gate measures the shipped long-ctx configuration, not
the f32 short-ctx one. Short arms use explicit
`--kv f16` so prefix identity is same-numerics.

Gate arm L1 prompt (chatml, empty think): "Count upward
from 1 to 5000. Write exactly one integer per line, in
order, with no other text. Do not stop, skip, summarize,
or conclude until you reach 5000." Dense-model FLOPs per
decode step do not depend on token content; an
unfinished enumeration is used only so greedy generation
actually sustains 4096 tokens instead of EOS-stopping.
Prompt disclosed; this is a speed gate, not a quality
claim. cap = prompt_len + 4096 >= 4096, so auto -> f16.

Arms, in order, fresh process each, loadavg +
MemAvailable recorded before/after each and sampled
every 10 s during long arms; memguard waits (<=600 s,
5 s poll) for MemAvailable >= 700 MB (short) /
>= 1050 MB (long) before starting an arm:
- S1 short_count: counting prompt, gen128, `--kv f16`.
- S2 short_pp128: `engine-v19-kvauto/ids_pp128.txt`,
  gen128, `--kv f16`.
- L1 long_count (THE GATE): counting prompt, gen4096,
  `--kv auto`.
- L2 long_pp128: pp128 ids, gen4096, `--kv auto`.

Reported per arm: wall_s (process), engine
prefill/decode/total tok/s, end-to-end gen/wall tok/s,
gen_n, gen_sha (sha256 of comma-joined gen ids, first
12), prompt_len, kv banner, peak HWM, load/mem.
L1 also decode step-ms buckets (steps 1-128, middle
128, last 128) to show ctx-growth cost. Single long run,
other workers active: no pairing possible, absolutes
labelled with measured load, not quoted as quiet.

## Hypotheses

Written and committed before any bench-longgen run:

- H1 gate wall [VM t1]: L1 wall >= 120 s and engine
  decode_s >= 120 s, gen_n = 4096 (no EOS truncation).
  Why: counting to 5000 is unfinished at 4096 tokens;
  decode step model below gives decode_s ~160–225 s.
- H2 L1 decode speed [VM t1]: engine decode
  18–26 tok/s; end-to-end gen/wall within 3% below it
  (load+prefill ~3 s of >150 s). Why: base step ~31 ms
  at ctx~190 (fair6/decode2 shipped dec ~30.5–31.9
  tok/s f32), f16 short-ctx cost ~4.6% (s296 paired
  0.954), attention extra ~7 us per ctx token f16
  (half the s163 f32 model 11.2 us) at mean ctx ~2090
  adds ~13 ms/step -> ~46 ms/step -> ~21.7 tok/s.
  Range covers loadavg up to ~2.5 steal.
- H3 ctx-growth [VM t1]: L1 last-128 step-ms median
  >= 1.25x first-128 median. Why: attention KV traffic
  grows ~30x in ctx (128 -> ~4100) and is ~13 ms of the
  ~46 ms mean step; first bucket ctx < 200, last > 4000.
- H4 prefix identity [VM t1]: L1 first 128 gen ids ==
  S1 gen ids exactly; L2 first 128 == S2 exactly.
  Why: greedy, same f16 numerics (auto resolves f16 at
  cap>=4096), cap size does not change per-token math.
- H5 pins [VM t1]: S2 gen_sha == f16 pin
  `4a9dee8c4031`; L2 prefix diverges from f32 pin
  trajectory by gen idx <= 64 (s149: idx 17).
- H6 L2 EOS truncation [VM t1]: L2 gen_n 300–900,
  wall < 45 s, i.e. pp128/gen4096 does NOT satisfy the
  minutes gate despite gen_count. Why: q3 think1024
  EOS at 532 on the same question.
- H7 memory [VM t1]: L1/L2 peak HWM <= 1.10 GB, no
  OOM, rc=0 all arms. Why: repack RSS ~455 MB + f16 KV
  ~455–462 MiB + tokenizer/buffers; memguard start
  threshold 1050 MB MemAvailable.
- H8 load [VM t1]: loadavg 1m at L1 start 0.5–2.5
  (sibling workers active, observed 0.49–1.95 while
  writing this). If > 2.5, absolutes are steal-affected
  and only the >=120 s gate + identity claims stand.

## Hypotheses checked (run 1, 01:34–01:40 IST)

Severe sibling contention: loadavg 1m 1.9 -> 3.7 -> 2.24,
MemAvailable 490 MB at harness start. Engine timing lines
are the speed evidence; harness wall_s is quantized up by
0–10 s (10 s poll sleep bug in run.py, fixed in run2.py),
so run-1 e2e tok/s is invalid and not quoted. True L1
wall ~= total_s 242.77 + load/tokenizer, < reported
250.01 s. Evidence: results.json, summary.txt, run_*.txt.

| # | predicted [VM t1] | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | L1 wall+decode >=120 s, gen=4096 | decode_s 235.31, gen_n 1892 EOS at count 500 | failed as designed | duration passed only via contention; quiet extrapolation 1892/~22 tok/s ~86 s would fail. Rerun with sustained prompt (below) |
| H2 | L1 decode 18–26 tok/s | 8.04 tok/s | failed | contention, see H8; absolutes unquotable |
| H3 | last128 step >=1.25x first128 | 72.15 vs 134.0 ms (inverse) | failed | contention cleared during run, swamping ctx growth |
| H4 | prefix identity L1/S1, L2/S2 | both exact | held | same-numerics prefix gate works |
| H5 | S2 sha 4a9dee8c4031, div vs f32 <=64 | sha exact, first div idx 17 both S2/L2 | held | f16 pin + s149 divergence reproduced |
| H6 | L2 gen 300–900, wall <45 s | gen 180 EOS, total_s 8.83, dec 27.97 tok/s as load fell | direction held, gen below range | pp128/gen4096 definitively not a minutes gate |
| H7 | HWM <=1.10 GB, rc=0 | max HWM 680,732 KiB (L1), all rc=0 | held | auto-f16 + repack memory safe; note HWM < predicted because KV pages beyond EOS point untouched |
| H8 | L1 load start 0.5–2.5 | 3.70 | failed | per H8 rule only gate-duration + identity stand from run 1 |

## Rerun hypotheses (before run 2)

Run 2 fixes the two run-1 design failures: (a) sustained
generation — raw-text enumeration continuation
(`--raw --prompt "1\n2\n...\n50\n"`), where after a round
number the natural continuation is the next integer, not
a chat-turn EOS; (b) harness wall timing (0.2 s poll,
10 s sampling) in run2.py. Arms: S3 raw gen128 `--kv
f16`; L3 raw gen4096 `--kv auto` (cap ~4196 -> f16).
Start gate: wait <=600 s for loadavg1m < 2.0 and
MemAvailable >= 1050 MB (L3) / 700 MB (S3); on timeout
run anyway and label. Same binary/model/taskset/repack.

- R1 gate [VM t1]: L3 gen_n = 4096 (no EOS), wall
  >= 120 s and decode_s >= 120 s.
- R2 speed [VM t1]: L3 decode 16–27 tok/s, e2e gen/wall
  within 4% below decode tok/s. Why: H2 step model at
  mean ctx ~2150, widened for residual contention.
  S3 decode 22–34 tok/s if load start < 2.0.
- R3 ctx growth [VM t1]: L3 last128 step-ms median
  >= 1.20x first128, unless loadavg1m sampled range
  during L3 spans > 1.0, in which case inconclusive
  (predeclared, per H3 failure mode).
- R4 identity [VM t1]: L3 first 128 gen ids == S3 ids.
- R5 memory [VM t1]: L3 HWM <= 1.10 GB, rc=0.

## Hypotheses checked (run 2, 01:41–01:47 IST)

Loadavg 1m sampled 0.99–1.18 throughout L3 (includes
this t1 process; siblings light), MemAvailable 1978 MB
at L3 start. Evidence: results2.json, summary2.txt,
run_S3_short_raw.txt, run_L3_long_raw.txt. L3 text is a
clean enumeration 51 -> 1069, no EOS, no loop.

| # | predicted [VM t1] | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| R1 | gen=4096, wall+decode >=120 s | gen 4096/4096, wall 332.91 s, decode_s 328.06 | held | **minutes gate PASS** on shipped kvauto `--kv auto` (cap4237 -> f16), repack |
| R2 | L3 decode 16–27, e2e within 4%; S3 22–34 | L3 decode 12.48 tok/s, e2e 12.30 (1.4% below); S3 28.74 | failed (L3 range), e2e+S3 held | attention ctx cost ~3x the H2 model, see R3 |
| R3 | last128 step >=1.20x first128 | 123.7 vs 34.0 ms = 3.64x, mid128 78.75 ms | held, far above | slope ~(123.7-34)/(4173-205) ~22.6 us per ctx token f16, vs 7 us modeled from s163 microbench; attention ~76% of step at ctx~4.2k (extrapolated base ~29 ms) |
| R4 | L3 prefix == S3 | exact, S3 sha `fdd7fe93de17`, L3 sha `30aa7cc79e15` | held | same-ids identity over full 4096 |
| R5 | HWM <=1.10 GB, rc=0 | 932,880 KiB, rc=0 | held | auto-f16 KV (cap4237) + repack fits comfortably |

## Verdict (s432)

Gate PASS [VM t1]: shipped `engine-v19-kvauto`
(`--kv auto` -> f16 at cap4237, `--prefill repack
--chunk 64`, taskset -c 3, Qwen3-0.6B Q4_K_M) sustained
a full 4096-token generate in wall 332.91 s: prefill
47.17 tok/s (141 tok), decode 12.48 tok/s over 4095
steps, end-to-end 12.30 gen tok/s, gen_sha
`30aa7cc79e15`, first-128 ids identical to the short
same-numerics run. Single run, load ~1.0 stable, no
ggml arm and no pairing — no ggml ratio is claimed
from this, and the number is the auto-f16 long-ctx
configuration, not f32 short-ctx (28.74 tok/s decode
at ctx~200 in S3, same session [VM t1]).

Finding that changes beliefs: decode attention/KV cost
at long ctx is ~22.6 us per ctx token [VM t1], ~3x the
s163 modeled 11.2 us f32 / ~7 us assumed f16, so mean
decode over a 4k generate (12.48 tok/s) is less than
half the short-ctx rate and the last-128 rate is
~8.1 tok/s. Long-generation speed is attention-bound,
not matmat-bound; decode-attention/KV-traffic work
outranks further short-ctx decode tuning for
minutes-long generates. Also measured: chat prompts
EOS-truncate (pp128 gen180, counting chat gen1892 at
count 500) — any future minutes gate must use a
sustained prompt (raw enumeration worked) or an
ignore-EOS mode, which the shipped engine lacks.
