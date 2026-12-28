# perf-slimq6 — slim Q6 repack layouts vs r32-i8 (s198)

Question: does a slimmer Q6 block than r32-i8 (276 B/block) win when
the kernel uses AVX2 `maddubs` (the Rattle i16-domain lohi-212 in
perf-decode-q6 lost 15–19% token; s122 called slim-repack "the lever"
for Q6 bandwidth — this tests that in C intrinsics).

Layouts (256 elems, 16 subblocks×16, i8 scales[16], f32 d):
- A r32i8-276: u[256] u8 (c+32) + meta = 276 B (baseline)
- B lohi-212: lo4 packed[128] + hi2 field-major packed[64] + meta = 212 B
- C hybrid-244: u[128] + lo4[64] + hi2[32] + meta = 244 B

Kernel: `maddubs(u,q)` → `madd` ones → per-subblock exact T with
−32·bsum correction; slim unpacks lo (and/shift) and hi
(cvtepu8_epi32 + field extract + packus + permutexvar) then same dot.
Matrix 24576×1024 synthetic u∈[0,63], q∈[−127,127], 15 interleaved
rotated rounds, `taskset -c 3` [VM t1].

## Result: slim loses, hybrid loses — do not integrate

Exactness: all 24576 row outputs bit-identical A=B=C (oracle T
checked); bad=0 both runs.

Paired-median speed vs A [VM t1, severe sibling contention —
absolutes ~10× depressed and unquotable, ratios are the claim]:
- B212: 0.414× (run1), 0.517× (run2)
- C244: 0.776× (run1), 0.571× (run2)

Saving 23% (B) / 12% (C) traffic does not pay for unpack: hi2 field
extraction is ~20 vector ops per 64 elems vs 2 maddubs+madd for the
same elems in A. This confirms perf-decode-q6's Rattle-domain verdict
in the maddubs domain and closes slim-repack as the Q6 lever at
212–244 B with this unpack shape. Remaining Q6 headroom is kernel
scheduling (r32-i8-2acci, perf-decode-q6) / VNNI dispatch (s133),
not bytes/block. A cheaper hi unpack (PDEP/LUT-shuffle) is the only
untested variant; it would need to cut unpack ops ~4× to break even
at B's traffic saving — not recommended without a quiet-VM cell.

Integration sketch (if ever revisited): converter emits B/C beside
RepQ6, kernel `q6_t_slim` mirroring slim64, gen_sha gate; no engine
change made here.

Run: `sh build.sh && taskset -c 3 ./slimq6_bench`
