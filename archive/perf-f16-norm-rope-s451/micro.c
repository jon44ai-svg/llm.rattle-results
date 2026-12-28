/* s451 paired table-load microbench [VM t1].
 * Variants (8 elems/iter, widen + FMA accumulate):
 *   f32      plain _mm256 load
 *   f16c     _mm256_cvtph_ps (F16C; upper bound, not in Rattle)
 *   f16shift kv16_load shift trick (Rattle-realistic path)
 *   bf16     <<16 reinterpret (exact promotion)
 * Workloads: norm table 65536 elems (256KiB f32, L2), rope row
 * 128 elems (L1, repeated), stream 16M elems (64MiB f32, DRAM).
 * Interleaved rounds, order rotated; median ns/elem + median
 * paired ratio vs f32. Run: taskset -c 3 ./micro
 */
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
static uint16_t f32_to_f16(float x) {
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT);
}
static uint16_t f32_to_bf16(float x) {
    uint32_t b; memcpy(&b, &x, 4);
    return (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

typedef float (*kernel)(const void *tab, size_t n, long reps);
/* 4 independent accumulators, 32 elems/iter: v1 single-acc was
 * FMA-latency-chain bound (0.175 ns/elem all variants). */

static float k_f32(const void *tab, size_t n, long reps) {
    const float *w = tab;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 c = _mm256_set1_ps(1.0001f);
    for (long r = 0; r < reps; r++)
        for (size_t i = 0; i < n; i += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), c, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), c, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), c, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), c, a3);
        }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    float out[8]; _mm256_storeu_ps(out, acc);
    return out[0] + out[7];
}
#define LOAD8_F16C(w, i) \
    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((w) + (i))))
static float k_f16c(const void *tab, size_t n, long reps) {
    const uint16_t *w = tab;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 c = _mm256_set1_ps(1.0001f);
    for (long r = 0; r < reps; r++)
        for (size_t i = 0; i < n; i += 32) {
            a0 = _mm256_fmadd_ps(LOAD8_F16C(w, i), c, a0);
            a1 = _mm256_fmadd_ps(LOAD8_F16C(w, i + 8), c, a1);
            a2 = _mm256_fmadd_ps(LOAD8_F16C(w, i + 16), c, a2);
            a3 = _mm256_fmadd_ps(LOAD8_F16C(w, i + 24), c, a3);
        }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    float out[8]; _mm256_storeu_ps(out, acc);
    return out[0] + out[7];
}
static __m256 load8_f16shift(const uint16_t *w, size_t i,
                              __m256 scale) {
    __m256i h = _mm256_cvtepu16_epi32(
        _mm_loadu_si128((const __m128i *)(w + i)));
    __m256i sign = _mm256_slli_epi32(
        _mm256_and_si256(h, _mm256_set1_epi32(0x8000)), 16);
    __m256i mag = _mm256_slli_epi32(
        _mm256_and_si256(h, _mm256_set1_epi32(0x7fff)), 13);
    return _mm256_mul_ps(
        _mm256_castsi256_ps(_mm256_or_si256(sign, mag)), scale);
}
static float k_f16shift(const void *tab, size_t n, long reps) {
    const uint16_t *w = tab;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 c = _mm256_set1_ps(1.0001f);
    __m256 scale = _mm256_set1_ps(5.192296858534828e33f); /* 2^112 */
    for (long r = 0; r < reps; r++)
        for (size_t i = 0; i < n; i += 32) {
            a0 = _mm256_fmadd_ps(load8_f16shift(w, i, scale), c, a0);
            a1 = _mm256_fmadd_ps(load8_f16shift(w, i + 8, scale), c, a1);
            a2 = _mm256_fmadd_ps(load8_f16shift(w, i + 16, scale), c, a2);
            a3 = _mm256_fmadd_ps(load8_f16shift(w, i + 24, scale), c, a3);
        }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    float out[8]; _mm256_storeu_ps(out, acc);
    return out[0] + out[7];
}
static __m256 load8_bf16(const uint16_t *w, size_t i) {
    __m256i h = _mm256_cvtepu16_epi32(
        _mm_loadu_si128((const __m128i *)(w + i)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(h, 16));
}
static float k_bf16(const void *tab, size_t n, long reps) {
    const uint16_t *w = tab;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256 c = _mm256_set1_ps(1.0001f);
    for (long r = 0; r < reps; r++)
        for (size_t i = 0; i < n; i += 32) {
            a0 = _mm256_fmadd_ps(load8_bf16(w, i), c, a0);
            a1 = _mm256_fmadd_ps(load8_bf16(w, i + 8), c, a1);
            a2 = _mm256_fmadd_ps(load8_bf16(w, i + 16), c, a2);
            a3 = _mm256_fmadd_ps(load8_bf16(w, i + 24), c, a3);
        }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    float out[8]; _mm256_storeu_ps(out, acc);
    return out[0] + out[7];
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(void) {
    const char *names[4] = {"f32", "f16c", "f16shift", "bf16"};
    kernel ks[4] = {k_f32, k_f16c, k_f16shift, k_bf16};
    struct { const char *name; size_t n; long reps; } wl[3] = {
        {"norm65k", 65536, 2000},
        {"rope128", 128, 1000000},
        {"stream16M", 16u << 20, 10},
    };
    size_t maxn = 16u << 20;
    float *wf = aligned_alloc(64, maxn * 4);
    uint16_t *wh = aligned_alloc(64, maxn * 2);
    uint16_t *wb = aligned_alloc(64, maxn * 2);
    srand(451);
    for (size_t i = 0; i < maxn; i++) {
        wf[i] = 0.5f + (rand() % 1000) / 1000.0f; /* norm-like */
        wh[i] = f32_to_f16(wf[i]);
        wb[i] = f32_to_bf16(wf[i]);
    }
    const void *tabs[4] = {wf, wh, wh, wb};
    /* correctness spot check: widened sums agree to rounding */
    for (int v = 0; v < 4; v++)
        printf("check %s sum=%.4f\n", names[v],
               ks[v](tabs[v], 65536, 1));
    enum { ROUNDS = 11 };
    for (int w = 0; w < 3; w++) {
        double ns[4][ROUNDS], ratio[4][ROUNDS];
        volatile float sink = 0;
        for (int v = 0; v < 4; v++) /* warm */
            sink += ks[v](tabs[v], wl[w].n, wl[w].reps / 10 + 1);
        for (int r = 0; r < ROUNDS; r++) {
            for (int s = 0; s < 4; s++) {
                int v = (s + r) % 4; /* rotate order */
                double t0 = now_s();
                sink += ks[v](tabs[v], wl[w].n, wl[w].reps);
                double dt = now_s() - t0;
                ns[v][r] = dt * 1e9 / ((double)wl[w].n * wl[w].reps);
            }
            for (int v = 0; v < 4; v++) ratio[v][r] = ns[0][r] / ns[v][r];
        }
        printf("%s n=%zu reps=%ld sink=%.3f\n", wl[w].name, wl[w].n,
               wl[w].reps, (double)sink);
        for (int v = 0; v < 4; v++) {
            double m = median(ns[v], ROUNDS);
            double mr = median(ratio[v], ROUNDS);
            printf("  %-8s %8.4f ns/elem  %6.2f Gelem/s  "
                   "paired_vs_f32=%.3fx\n",
                   names[v], m, 1.0 / m, mr);
        }
    }
    return 0;
}
