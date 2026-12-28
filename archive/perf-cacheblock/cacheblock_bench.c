// s139: row-tile (cache blocking) sweep for Q4_K-like matmat.
// Weights u8 0..15 (unpacked Q4 values, 1 B/elem; packed Q4_K is
// 0.5625 B/elem so tile byte sizes here are ~1.78x the packed tile),
// activations i8 token-major X[t*K+k]. Inner dot = AVX-VNNI-256
// vpdpbusd (s133 winner on this VM), 4 accumulators, horizontal
// reduce per (r,t). Nibble unpack/scales/epilogue excluded: this
// isolates loop order / cache residency, like perf-dispatch.
//
// Loop order swept: for rb in row-tiles of Rb rows:
//                      for t in 0..T:
//                        for r in tile: out[r*T+t] = dot(W[r], X[t])
// Rb=1  == row-outer (weight read once, X re-read per row;
//          engine-v17 matmat order, modulo its ActsT layout)
// Rb=R  == token-outer (X row hot, whole W re-streamed per token)
// Between: weight tile Rb*K bytes is re-read T times; it should
// stay in L2 (1 MiB, shared by vCPU pair) or L3 (32 MiB) per
// perf-roofline, while the X row (K bytes) stays in L1.
//
// Shapes (Qwen3-0.6B H1024 I3072):
//   gate  R=3072  K=1024  T=64,128   (prefill chunk64/128)
//   down  R=1024  K=3072  T=64,128
//   dec   R=131072 K=1024 T=1        (logits-like streaming)
//   decL3 R=16384 K=1024  T=1        (16 MiB, L3-resident repeat)
// Paired vs Rb=1, ROUNDS alternating pairs, median paired ratio.
// Checksum: int64 sum of out[] must match across all Rb and a
// scalar oracle on the first 64 rows, every shape.
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}

__attribute__((target("avx2,avxvnni")))
static int32_t dot_vnni(const uint8_t *w, const int8_t *x, int K) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (int k = 0; k < K; k += 128) {
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(w + k)),
                                    _mm256_loadu_si256((const __m256i *)(x + k)));
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(w + k + 32)),
                                    _mm256_loadu_si256((const __m256i *)(x + k + 32)));
        a2 = _mm256_dpbusd_epi32(a2, _mm256_loadu_si256((const __m256i *)(w + k + 64)),
                                    _mm256_loadu_si256((const __m256i *)(x + k + 64)));
        a3 = _mm256_dpbusd_epi32(a3, _mm256_loadu_si256((const __m256i *)(w + k + 96)),
                                    _mm256_loadu_si256((const __m256i *)(x + k + 96)));
    }
    __m256i s = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    __m128i lo = _mm256_castsi256_si128(s), hi = _mm256_extracti128_si256(s, 1);
    __m128i q = _mm_add_epi32(lo, hi);
    q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0x4e));
    q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0xb1));
    return _mm_cvtsi128_si32(q);
}

__attribute__((target("avx2,avxvnni")))
static void run_tile(const uint8_t *W, const int8_t *X, int32_t *out,
                     int R, int K, int T, int Rb) {
    for (int rb = 0; rb < R; rb += Rb) {
        int rend = rb + Rb < R ? rb + Rb : R;
        for (int t = 0; t < T; t++) {
            const int8_t *x = X + (size_t)t * K;
            for (int r = rb; r < rend; r++)
                out[(size_t)r * T + t] = dot_vnni(W + (size_t)r * K, x, K);
        }
    }
}

static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return d < 0 ? -1 : d > 0;
}

#define ROUNDS 31
static void bench_shape(const char *name, int R, int K, int T,
                        const int *tiles, int ntiles) {
    uint8_t *W = aligned_alloc(64, (size_t)R * K);
    int8_t *X = aligned_alloc(64, (size_t)T * K);
    int32_t *out = aligned_alloc(64, (size_t)R * T * 4);
    if (!W || !X || !out) { fprintf(stderr, "alloc fail\n"); exit(1); }
    for (size_t i = 0; i < (size_t)R * K; i++) W[i] = rng() & 15;
    for (size_t i = 0; i < (size_t)T * K; i++) X[i] = (int)(rng() % 255) - 127;

    // scalar oracle, first 64 rows
    int64_t oracle = 0;
    int orows = R < 64 ? R : 64;
    for (int r = 0; r < orows; r++)
        for (int t = 0; t < T; t++) {
            int64_t s = 0;
            for (int k = 0; k < K; k++)
                s += (int64_t)W[(size_t)r * K + k] * X[(size_t)t * K + k];
            oracle += s;
        }

    // Measurement: ROUNDS rounds, every variant once per round in
    // rotated order (interleaved). Quota/contention phases on this
    // VM are bimodal (~2x) and drift over seconds, so per-variant
    // blocks confound; interleaving + reporting min-time (contention
    // only slows) and same-round paired ratio vs Rb=1 are the
    // mitigations. Rb=1 self-ratio is the noise floor check.
    double ratio[32][ROUNDS], min_dt[32], dt_round[32];
    for (int i = 0; i < 32; i++) min_dt[i] = 1e30;
    run_tile(W, X, out, R, K, T, 1);  // warmup
    int64_t ref_sum = 0;
    for (size_t j = 0; j < (size_t)R * T; j++) ref_sum += out[j];
    for (int round = 0; round < ROUNDS; round++) {
        for (int i = 0; i < ntiles; i++) {
            int idx = (i + round) % ntiles;
            double t0 = now_s();
            run_tile(W, X, out, R, K, T, tiles[idx]);
            double dt = now_s() - t0;
            int64_t sum = 0, osum = 0;
            for (size_t j = 0; j < (size_t)R * T; j++) sum += out[j];
            for (int r = 0; r < orows; r++)
                for (int t = 0; t < T; t++) osum += out[(size_t)r * T + t];
            if (osum != oracle || sum != ref_sum) {
                fprintf(stderr, "CHECKSUM MISMATCH %s Rb=%d\n", name, tiles[idx]);
                exit(1);
            }
            dt_round[idx] = dt;
            if (dt < min_dt[idx]) min_dt[idx] = dt;
        }
        int base_idx = 0;
        for (int i = 0; i < ntiles; i++) if (tiles[i] == 1) base_idx = i;
        for (int i = 0; i < ntiles; i++)
            ratio[i][round] = dt_round[base_idx] / dt_round[i];
    }
    double elems = (double)R * K * T;
    int base_idx = 0;
    for (int i = 0; i < ntiles; i++) if (tiles[i] == 1) base_idx = i;
    printf("\n%s R=%d K=%d T=%d  W=%.2f MiB X=%.0f KiB  elems=%.0fM\n",
           name, R, K, T, (double)R * K / 1048576.0,
           (double)T * K / 1024.0, elems / 1e6);
    printf("%8s %10s %12s %10s %12s\n", "Rb", "tile KiB", "best Gelem/s",
           "min vs 1", "paired-med");
    for (int i = 0; i < ntiles; i++) {
        qsort(ratio[i], ROUNDS, sizeof(double), cmp_d);
        printf("%8d %10.0f %12.2f %10.3f %12.3f\n", tiles[i],
               (double)tiles[i] * K / 1024.0,
               elems / min_dt[i] / 1e9, min_dt[base_idx] / min_dt[i],
               ratio[i][ROUNDS / 2]);
    }
    free(W); free(X); free(out);
}

int main(void) {
    if (!__builtin_cpu_supports("avx2")) { fprintf(stderr, "no avx2\n"); return 1; }
    printf("cacheblock_bench: vpdpbusd-256 dot, interleaved %d rounds, min + paired median\n", ROUNDS);
    const int gate_tiles[] = {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 3072};
    const int down_tiles[] = {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    const int dec_tiles[] = {1, 64, 512, 4096, 131072};
    const int decl3_tiles[] = {1, 64, 512, 4096, 16384};
    bench_shape("gate", 3072, 1024, 64, gate_tiles, 11);
    bench_shape("gate", 3072, 1024, 128, gate_tiles, 11);
    bench_shape("down", 1024, 3072, 64, down_tiles, 10);
    bench_shape("down", 1024, 3072, 128, down_tiles, 10);
    bench_shape("decode-stream", 131072, 1024, 1, dec_tiles, 5);
    bench_shape("decode-L3", 16384, 1024, 1, decl3_tiles, 5);
    printf("\nALL CHECKSUMS MATCH\n");
    return 0;
}
