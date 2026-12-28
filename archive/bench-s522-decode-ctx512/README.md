# bench-s522-decode-ctx512 — decode at ctx512, fair depth (s522)

Gap this closes: bench-fair6 decode ratio 0.7734 [VM t1] compared
engine decode at ctx128–254 against ggml tg128 at depth 0 (engine
handicapped, disclosed there). Here both sides decode starting at
ctx512, same session, interleaved.

Arms, Qwen3-0.6B Q4_K_M (`ac2d9771…d524a`), t1, `taskset -c 3`,
5 rounds AB/BA alternating, gen64:
- A = shipped `engine-v19-kvauto` (binary `/tmp/s522/engine_v19kvauto`,
  rebuilt pre-run after /tmp clear, same 870416 B as fair6 binary, from engine.rt sha256 `544fb7df…`, identical to this
  worktree's `engine-v19-kvauto/engine.rt`), default `--kv f32`,
  `--ids` = `ids_pp128.txt` pattern x4 = 512 prompt ids (bench-longctx
  precedent), `--gen 64 --prefill orig-drop --chunk 64`.
  Decode steps run at ctx512–575 (fewer if EOS stops early).
- C = ggml llama-bench b13368 (pinned prebuilt, as fair6),
  `-pg 512,64 -r 1 -t 1 -ngl 0`: pp512 then tg64 at ctx512-575,
  same shape as A. (First attempt used `-p 0 -n 64 -d 512`:
  aborted after r1 under loadavg 9.5-15.9, tg64@d512 read
  0.75 tok/s [VM t1 contended] vs A 3.76 — depth-fill appears
  inside that tg timing and/or contention was extreme; raw in
  `aborted-depth-method/`. Method corrected to `-pg` before any
  valid round; hypotheses below unchanged.)
  ggml KV cache defaults f16 vs engine f32 default — shipped
  defaults both sides, as in fair6; disclosed asymmetry, not hidden.
- One Paris verify run (A, gen32) before timed rounds.
- pp512 paired ratio is a descriptive secondary (no hypothesis).

## Hypotheses

Written before any s522 run (Jon rule 12), 2026-12-28 ~04:57 IST.
Loadavg 1m 1.85 at writing (wave26 siblings); paired ratios are
the quotable result if load stays >=1.5.

- H1 identity [VM t1]: A gen_sha identical across all 5 rounds;
  Paris verify answers Paris. Why: greedy deterministic, same
  binary/model/prompt every round.
- H2 engine decode [VM t1]: A decode median 24–31 tok/s at
  ctx512+. Why: fair6 A decode 30.55 tok/s at ctx128–254 [VM t1];
  bench-longctx modeled attention ~11.2 us/ctx-token adds ~4 ms/step
  going ctx~191 -> ~543 avg, i.e. ~27 tok/s quiet; contention
  widens downward.
- H3 ggml decode [VM t1]: C tg64@depth512 median 34–42 tok/s.
  Why: fair6 ggml tg128 depth0 39.50 tok/s [VM t1]; ggml f16-KV
  attention at depth512 costs a few % on a 0.6B, not a class change.
- H4 ratio [VM t1]: paired-median A/C decode 0.63–0.80, below
  fair6's 0.7734 point estimate or near it. Why: depth-matching
  helps A (ggml now pays depth too) but A's f32-KV attention cost
  grows faster with ctx than ggml's f16; net direction uncertain,
  range spans both. A ratio >0.80 would mean depth was most of
  fair6's handicap; <0.63 means A's attention scaling is the story.
- H5 EOS/steps [VM t1]: A decode_steps may truncate below 63
  (bench-longctx ctx1024 EOS at 18 with the same repeated pattern;
  ctx128 ran full). If median steps <32, decode rate is still
  reported but flagged short-window/noisier, and ctx drift is
  smaller (steps stay nearer 512). No post-hoc prompt swap.
- H6 load [VM t1]: loadavg 1m >=1.5 during rounds (siblings);
  absolutes steal-affected, paired ratio is the headline.

## Hypotheses checked

**INCONCLUSIVE — no valid round completed [VM t1].** Five attempts
2026-12-28 04:58–05:49 IST, all aborted; sibling waves (s515-s558)
kept loadavg 1m mostly 2–15 and MemAvailable 0.12–1.8 GB on this
1.5-CPU-quota VM. Quoting a ratio from these windows would be
fabrication: attempt3 r1 paired tg ratio read 0.154 [VM t1
contended] (A 2.13 vs C 13.84 tok/s) purely from nonstationary
steal between the two windows. Row stays not-done; rerun quiet.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 identity | same gen_sha, Paris | Paris true both verifies; A ctx512 gen_sha `d58d6e2e9553` both completed A runs | held (partial) | identity fine; `d58d…` = bench-longctx ctx1024 sha, same saturated continuation |
| H2 A decode 24–31 | 24–31 tok/s | 3.76 / 2.13 tok/s contended (load 15.9 / 3.0) | inconclusive | absolutes ~10x steal-hit; quiet rerun needed |
| H3 ggml tg 34–42 | 34–42 tok/s | 13.84 tok/s contended (`-pg`); 0.75 with `-d 512` method | inconclusive | `-d` tg timing includes depth-fill effect — use `-pg 512,64` (method finding, kept) |
| H4 ratio 0.63–0.80 | paired median | only contended r1 0.154, invalid | inconclusive | fair6 0.7734 handicap question still open |
| H5 EOS truncation | steps may <63 | decode_steps=17, gen_n=18 both A runs | held | short-window flag applies; ctx stays 512–529, drift minimal; gen64 wasted past EOS — quiet rerun could use gen32 both sides, but changing now would break pre-registration comparability; keep gen64 |
| H6 load >=1.5 | paired only | load 1m 2–15.9, attempt2 OOM rc=-9, avail down to 123 MB | held, worse | even paired invalid at this steal nonstationarity; quiet gate load<2.0 x3 + avail>1.2GB never passed in ~37 min of waiting (wait-attempt4/5.log) |

Attempts: 1 `aborted-depth-method/` (`-d 512`, load 9.5–15.9),
2 `aborted-oom/` (rc=-9 both A runs), 3 `aborted-contended/`
(r1 ratio 0.154 invalid), 4–5 quiet-gate waits never passed
(load back to 4.97, avail 123 MB spike at 05:48 IST).

Rerun (quiet VM, ~3 min): rebuild binary if `/tmp/s522` cleared
(command in git history / build.log note: rattle build of
`engine-v19-kvauto/engine.rt`, expect 870416 B, one simplify
note), then `bash bench-s522-decode-ctx512/wait_run.sh` — it
gates on load<2.0 x3 + avail>1.2GB then runs `run.py`
(5r AB/BA, A gen64 ctx512 vs ggml `-pg 512,64` [VM t1]).
Fill a fresh Hypotheses-checked table from that run; do not
reuse the contended numbers above as absolutes or ratios.
