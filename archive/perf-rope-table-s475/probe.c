// s475 rope table cache exact probe. No VNNI intrinsics; AVX512F
// __m512 mirrors engine Simd<f32,16>. -ffp-contract=off: engine
// asserts no FMA in qk_norm_rope_kv. No fast-math: libm exactness
// is the thing being tested.
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

#define D 128
#define HALF 64
#define NQ 16
#define NKV 8

// Shipped formula (engine.rt:7465): powf per (pos,i).
static void build_cur(float *cos_t, float *sin_t, int cap, float theta) {
    for (int rp = 0; rp < cap; rp++)
        for (int ri = 0; ri < HALF; ri++) {
            float freq = powf(theta, -(2.0f * (float)ri) / (float)D);
            float ang = (float)rp * freq;
            cos_t[rp * HALF + ri] = cosf(ang);
            sin_t[rp * HALF + ri] = sinf(ang);
        }
}
// freqhoist: freq depends only on ri.
static void build_freqhoist(float *cos_t, float *sin_t, int cap, float theta) {
    float freq[HALF];
    for (int ri = 0; ri < HALF; ri++)
        freq[ri] = powf(theta, -(2.0f * (float)ri) / (float)D);
    for (int rp = 0; rp < cap; rp++)
        for (int ri = 0; ri < HALF; ri++) {
            float ang = (float)rp * freq[ri];
            cos_t[rp * HALF + ri] = cosf(ang);
            sin_t[rp * HALF + ri] = sinf(ang);
        }
}
static void freq_of(float *freq, float theta) {
    for (int ri = 0; ri < HALF; ri++)
        freq[ri] = powf(theta, -(2.0f * (float)ri) / (float)D);
}
// onfly: one row per token from freq[64].
static void row_onfly(float *rc, float *rs, const float *freq, int pos) {
    for (int ri = 0; ri < HALF; ri++) {
        float ang = (float)pos * freq[ri];
        rc[ri] = cosf(ang);
        rs[ri] = sinf(ang);
    }
}
static void row_sincos(float *rc, float *rs, const float *freq, int pos) {
    for (int ri = 0; ri < HALF; ri++) {
        float ang = (float)pos * freq[ri];
        sincosf(ang, &rs[ri], &rc[ri]);
    }
}

// Apply: 24 heads (16Q+8K) x d128, shipped reload form.
static void apply_reload(float *q, float *k, const float *cos_t,
                         const float *sin_t, int pos) {
    float *bufs[2] = {q, k}; int heads[2] = {NQ, NKV};
    for (int b = 0; b < 2; b++)
        for (int j = 0; j < heads[b]; j++) {
            float *v = bufs[b] + j * D;
            for (int c = 0; c < HALF; c += 16) {
                __m512 a = _mm512_loadu_ps(v + c);
                __m512 bb = _mm512_loadu_ps(v + HALF + c);
                __m512 cv = _mm512_loadu_ps(cos_t + pos * HALF + c);
                __m512 sv = _mm512_loadu_ps(sin_t + pos * HALF + c);
                _mm512_storeu_ps(v + c, _mm512_sub_ps(_mm512_mul_ps(a, cv),
                                                      _mm512_mul_ps(bb, sv)));
                _mm512_storeu_ps(v + HALF + c,
                                 _mm512_add_ps(_mm512_mul_ps(bb, cv),
                                               _mm512_mul_ps(a, sv)));
            }
        }
}
// Hoist: cv/sv vectors loaded once, reused across all heads.
static void apply_hoist(float *q, float *k, const float *cos_t,
                        const float *sin_t, int pos) {
    __m512 cv[4], sv[4];
    for (int c = 0; c < 4; c++) {
        cv[c] = _mm512_loadu_ps(cos_t + pos * HALF + c * 16);
        sv[c] = _mm512_loadu_ps(sin_t + pos * HALF + c * 16);
    }
    float *bufs[2] = {q, k}; int heads[2] = {NQ, NKV};
    for (int b = 0; b < 2; b++)
        for (int j = 0; j < heads[b]; j++) {
            float *v = bufs[b] + j * D;
            for (int c = 0; c < 4; c++) {
                __m512 a = _mm512_loadu_ps(v + c * 16);
                __m512 bb = _mm512_loadu_ps(v + HALF + c * 16);
                _mm512_storeu_ps(v + c * 16,
                                 _mm512_sub_ps(_mm512_mul_ps(a, cv[c]),
                                               _mm512_mul_ps(bb, sv[c])));
                _mm512_storeu_ps(v + HALF + c * 16,
                                 _mm512_add_ps(_mm512_mul_ps(bb, cv[c]),
                                               _mm512_mul_ps(a, sv[c])));
            }
        }
}

int main(void) {
    printf("loadavg: "); fflush(stdout);
    system("cat /proc/loadavg");
    const float thetas[2] = {1e6f, 1e4f};
    // ---- exactness ----
    for (int t = 0; t < 2; t++) {
        int cap = 4096;
        float *c1 = malloc(cap * HALF * 4), *s1 = malloc(cap * HALF * 4);
        float *c2 = malloc(cap * HALF * 4), *s2 = malloc(cap * HALF * 4);
        build_cur(c1, s1, cap, thetas[t]);
        build_freqhoist(c2, s2, cap, thetas[t]);
        int fh_diff = memcmp(c1, c2, cap * HALF * 4) != 0 ||
                      memcmp(s1, s2, cap * HALF * 4) != 0;
        float freq[HALF]; freq_of(freq, thetas[t]);
        long onfly_diff = 0, sincos_diff = 0; int max_ulp = 0;
        float rc[HALF], rs[HALF];
        for (int pos = 0; pos < cap; pos++) {
            row_onfly(rc, rs, freq, pos);
            if (memcmp(rc, c1 + pos * HALF, HALF * 4) ||
                memcmp(rs, s1 + pos * HALF, HALF * 4)) onfly_diff++;
            row_sincos(rc, rs, freq, pos);
            for (int i = 0; i < HALF; i++) {
                int32_t a, b;
                memcpy(&a, &rc[i], 4); memcpy(&b, &c1[pos * HALF + i], 4);
                if (a != b) { sincos_diff++; int u = abs(a - b); if (u > max_ulp) max_ulp = u; }
                memcpy(&a, &rs[i], 4); memcpy(&b, &s1[pos * HALF + i], 4);
                if (a != b) { sincos_diff++; int u = abs(a - b); if (u > max_ulp) max_ulp = u; }
            }
        }
        printf("exact theta=%g cap=%d freqhoist_memcmp_diff=%d "
               "onfly_diff_rows=%ld/%d sincos_diff_entries=%ld/%ld max_ulp=%d\n",
               thetas[t], cap, fh_diff, onfly_diff, cap, sincos_diff,
               2L * cap * HALF, max_ulp);
        free(c1); free(s1); free(c2); free(s2);
    }
    // apply exactness: reload vs hoist on same inputs
    {
        int cap = 256;
        float *ct = malloc(cap * HALF * 4), *st = malloc(cap * HALF * 4);
        build_freqhoist(ct, st, cap, 1e6f);
        float q1[NQ * D], k1[NKV * D], q2[NQ * D], k2[NKV * D];
        srand(475);
        for (int i = 0; i < NQ * D; i++) q1[i] = q2[i] = (rand() / (float)RAND_MAX) - 0.5f;
        for (int i = 0; i < NKV * D; i++) k1[i] = k2[i] = (rand() / (float)RAND_MAX) - 0.5f;
        for (int pos = 0; pos < cap; pos++) {
            apply_reload(q1, k1, ct, st, pos);
            apply_hoist(q2, k2, ct, st, pos);
        }
        printf("exact apply reload_vs_hoist q_diff=%d k_diff=%d (256 pos)\n",
               memcmp(q1, q2, sizeof q1) != 0, memcmp(k1, k2, sizeof k1) != 0);
        free(ct); free(st);
    }
    // ---- build timing, paired interleaved ----
    const int caps[3] = {256, 4096, 40960};
    const int reps[3] = {200, 20, 2};
    for (int ci = 0; ci < 3; ci++) {
        int cap = caps[ci];
        float *ct = malloc((size_t)cap * HALF * 4), *st = malloc((size_t)cap * HALF * 4);
        double cur_ms[9], fh_ms[9], ratio[9]; double chk = 0;
        for (int r = 0; r < 9; r++) {
            double t0, t1;
            if (r % 2 == 0) {
                t0 = now_s(); for (int i = 0; i < reps[ci]; i++) build_cur(ct, st, cap, 1e6f);
                t1 = now_s(); cur_ms[r] = (t1 - t0) / reps[ci] * 1e3; chk += ct[cap * HALF - 1];
                t0 = now_s(); for (int i = 0; i < reps[ci]; i++) build_freqhoist(ct, st, cap, 1e6f);
                t1 = now_s(); fh_ms[r] = (t1 - t0) / reps[ci] * 1e3; chk += st[cap * HALF - 1];
            } else {
                t0 = now_s(); for (int i = 0; i < reps[ci]; i++) build_freqhoist(ct, st, cap, 1e6f);
                t1 = now_s(); fh_ms[r] = (t1 - t0) / reps[ci] * 1e3; chk += st[cap * HALF - 1];
                t0 = now_s(); for (int i = 0; i < reps[ci]; i++) build_cur(ct, st, cap, 1e6f);
                t1 = now_s(); cur_ms[r] = (t1 - t0) / reps[ci] * 1e3; chk += ct[cap * HALF - 1];
            }
            ratio[r] = cur_ms[r] / fh_ms[r];
        }
        printf("build cap=%d table_KiB=%d cur_ms_med=%.3f freqhoist_ms_med=%.3f "
               "paired_speedup_med=%.3f chk=%.6f\n",
               cap, cap * HALF * 8 / 1024, median(cur_ms, 9), median(fh_ms, 9),
               median(ratio, 9), chk);
        free(ct); free(st);
    }
    // ---- onfly row + apply timing, paired interleaved ----
    {
        int cap = 256;
        float *ct = malloc(cap * HALF * 4), *st = malloc(cap * HALF * 4);
        build_freqhoist(ct, st, cap, 1e6f);
        float freq[HALF]; freq_of(freq, 1e6f);
        float q[NQ * D], k[NKV * D];
        for (int i = 0; i < NQ * D; i++) q[i] = 0.01f * (i % 7 - 3);
        for (int i = 0; i < NKV * D; i++) k[i] = 0.01f * (i % 5 - 2);
        const int IT = 20000; // token-equivalents per round
        double onfly_us[11], sc_us[11], rel_us[11], hoi_us[11], aa_us[11];
        double r_hoi[11], r_aa[11]; double chk = 0;
        float rc[HALF], rs[HALF];
        for (int r = 0; r < 11; r++) {
            double t0;
            t0 = now_s();
            for (int i = 0; i < IT; i++) { row_onfly(rc, rs, freq, i & 255); chk += rc[63]; }
            onfly_us[r] = (now_s() - t0) / IT * 1e6;
            t0 = now_s();
            for (int i = 0; i < IT; i++) { row_sincos(rc, rs, freq, i & 255); chk += rs[63]; }
            sc_us[r] = (now_s() - t0) / IT * 1e6;
            // apply variants rotate order by round
            for (int v = 0; v < 3; v++) {
                int which = (v + r) % 3;
                t0 = now_s();
                if (which == 2)
                    for (int i = 0; i < IT; i++) apply_hoist(q, k, ct, st, i & 255);
                else
                    for (int i = 0; i < IT; i++) apply_reload(q, k, ct, st, i & 255);
                double us = (now_s() - t0) / IT * 1e6; chk += q[0] + k[0];
                if (which == 0) rel_us[r] = us;
                else if (which == 1) aa_us[r] = us;
                else hoi_us[r] = us;
            }
            r_hoi[r] = rel_us[r] / hoi_us[r];
            r_aa[r] = rel_us[r] / aa_us[r];
        }
        printf("onfly_row_us_med=%.3f sincos_row_us_med=%.3f (64 cos+64 sin / token)\n",
               median(onfly_us, 11), median(sc_us, 11));
        printf("apply24heads reload_us_med=%.3f hoist_us_med=%.3f aa_us_med=%.3f "
               "paired_hoist_speedup_med=%.3f paired_aa_med=%.3f chk=%.6f\n",
               median(rel_us, 11), median(hoi_us, 11), median(aa_us, 11),
               median(r_hoi, 11), median(r_aa, 11), chk);
        printf("apply per decode token x28 layers: reload=%.2f us hoist=%.2f us\n",
               median(rel_us, 11) * 28, median(hoi_us, 11) * 28);
        free(ct); free(st);
    }
    printf("loadavg: "); fflush(stdout);
    system("cat /proc/loadavg");
    return 0;
}
