// s440 Q8_0 prefill matmat synthetic gate. See README.md hypotheses.
// Q8_0 block: f16 d + 32 int8 qs (34 B). Kernel input is SoA:
// int8 codes (32 B/block) + pre-decoded f32 scales. Reference walks
// raw AoS blocks. Epilogue everywhere: acc += (d_w*d_a)*(float)isum,
// blocks in k order, -ffp-contract=off, so bit-identical is testable.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rnd(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

// Exact f16 -> f32, incl. subnormal/zero/inf/nan.
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else { // subnormal: normalize
            int e = -14;
            while (!(frac & 0x400)) { frac <<= 1; e--; }
            frac &= 0x3ff;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// ---- data ------------------------------------------------------------
// raw: nblocks * 34 B. SoA: q = nblocks*32 int8, d = nblocks f32.
typedef struct {
    uint8_t *raw;
    int8_t *q;
    float *d;
    int nblocks;
} Q8;

static Q8 make_q8(int nblocks, int edge) {
    Q8 s;
    s.nblocks = nblocks;
    s.raw = malloc((size_t)nblocks * 34);
    s.q = aligned_alloc(64, ((size_t)nblocks * 32 + 63) & ~63u);
    s.d = aligned_alloc(64, ((size_t)nblocks * 4 + 63) & ~63u);
    static const int8_t edge_qs[] = {-128, 127, -127, 0, 1, -1, 64, -64};
    static const uint16_t edge_d[] = {0x0000, 0x0001, 0x03ff, 0x1400,
                                      0x1c00, 0x8000, 0x3555, 0x0c00};
    for (int b = 0; b < nblocks; b++) {
        uint16_t dh;
        if (edge) {
            dh = edge_d[b % 8];
        } else { // normal f16, 2^-10 .. 2^-4-ish magnitudes
            dh = (uint16_t)(((5 + (rnd() % 7)) << 10) | (rnd() & 0x3ff));
        }
        memcpy(s.raw + (size_t)b * 34, &dh, 2);
        s.d[b] = f16_to_f32(dh);
        for (int i = 0; i < 32; i++) {
            int8_t v = edge ? edge_qs[(b * 32 + i) % 8]
                            : (int8_t)((int)(rnd() % 255) - 127);
            s.raw[(size_t)b * 34 + 2 + i] = (uint8_t)v;
            s.q[(size_t)b * 32 + i] = v;
        }
    }
    return s;
}
static void free_q8(Q8 *s) { free(s->raw); free(s->q); free(s->d); }

// ---- reference: scalar, raw AoS blocks -------------------------------
static void ref_aos(const Q8 *W, const Q8 *A, float *out,
                    int rows, int nb, int T) {
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int kb = 0; kb < nb; kb++) {
                const uint8_t *wb = W->raw + ((size_t)r * nb + kb) * 34;
                const uint8_t *ab = A->raw + ((size_t)t * nb + kb) * 34;
                uint16_t dhw, dha;
                memcpy(&dhw, wb, 2);
                memcpy(&dha, ab, 2);
                int32_t isum = 0;
                for (int i = 0; i < 32; i++)
                    isum += (int32_t)(int8_t)wb[2 + i] * (int32_t)(int8_t)ab[2 + i];
                acc += (f16_to_f32(dhw) * f16_to_f32(dha)) * (float)isum;
            }
            out[(size_t)t * rows + r] = acc;
        }
}

// f64 dequant oracle for one output element.
static double oracle_f64(const Q8 *W, const Q8 *A, int r, int t, int nb) {
    double acc = 0.0;
    for (int kb = 0; kb < nb; kb++) {
        const uint8_t *wb = W->raw + ((size_t)r * nb + kb) * 34;
        const uint8_t *ab = A->raw + ((size_t)t * nb + kb) * 34;
        uint16_t dhw, dha;
        memcpy(&dhw, wb, 2);
        memcpy(&dha, ab, 2);
        double dw = f16_to_f32(dhw), da = f16_to_f32(dha);
        for (int i = 0; i < 32; i++)
            acc += dw * (int8_t)wb[2 + i] * (da * (int8_t)ab[2 + i]);
    }
    return acc;
}

// ---- variants (SoA input) ---------------------------------------------
typedef void (*Kernel)(const Q8 *, const Q8 *, float *, int, int, int);

static void k_scalar(const Q8 *W, const Q8 *A, float *out,
                     int rows, int nb, int T) {
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int kb = 0; kb < nb; kb++) {
                const int8_t *wq = W->q + ((size_t)r * nb + kb) * 32;
                const int8_t *aq = A->q + ((size_t)t * nb + kb) * 32;
                int32_t isum = 0;
                for (int i = 0; i < 32; i++) isum += (int32_t)wq[i] * aq[i];
                acc += (W->d[(size_t)r * nb + kb] * A->d[(size_t)t * nb + kb]) *
                       (float)isum;
            }
            out[(size_t)t * rows + r] = acc;
        }
}

__attribute__((target("avx2"), always_inline))
static inline int32_t hsum256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// pmaddubsw sign/abs form (ggml-style). Domain: qs in [-127,127].
__attribute__((target("avx2"), always_inline))
static inline void maddubs_impl(const Q8 *W, const Q8 *A, float *out,
                                int rows, int nb, int T, const int B) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r++)
        for (int t0 = 0; t0 < T; t0 += B) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int kb = 0; kb < nb; kb++) {
                __m256i w = _mm256_loadu_si256(
                    (const __m256i *)(W->q + ((size_t)r * nb + kb) * 32));
                __m256i wabs = _mm256_sign_epi8(w, w); // unsigned operand
                float dw = W->d[(size_t)r * nb + kb];
                for (int b = 0; b < B; b++) {
                    int t = t0 + b;
                    __m256i a = _mm256_loadu_si256(
                        (const __m256i *)(A->q + ((size_t)t * nb + kb) * 32));
                    __m256i ax = _mm256_sign_epi8(a, w);
                    __m256i p16 = _mm256_maddubs_epi16(wabs, ax);
                    __m256i p32 = _mm256_madd_epi16(p16, ones);
                    acc[b] += (dw * A->d[(size_t)t * nb + kb]) *
                              (float)hsum256(p32);
                }
            }
            for (int b = 0; b < B; b++)
                out[(size_t)(t0 + b) * rows + r] = acc[b];
        }
}
__attribute__((target("avx2")))
static void k_maddubs_b1(const Q8 *W, const Q8 *A, float *o, int r, int nb, int T) {
    maddubs_impl(W, A, o, r, nb, T, 1);
}
__attribute__((target("avx2")))
static void k_maddubs_b4(const Q8 *W, const Q8 *A, float *o, int r, int nb, int T) {
    maddubs_impl(W, A, o, r, nb, T, 4);
}
__attribute__((target("avx2")))
static void k_maddubs_b8(const Q8 *W, const Q8 *A, float *o, int r, int nb, int T) {
    maddubs_impl(W, A, o, r, nb, T, 8);
}

// Widen-to-int16 + pmaddwd form. Exact for full int8 range incl -128.
__attribute__((target("avx2"), always_inline))
static inline void widen_impl(const Q8 *W, const Q8 *A, float *out,
                              int rows, int nb, int T, const int B) {
    for (int r = 0; r < rows; r++)
        for (int t0 = 0; t0 < T; t0 += B) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int kb = 0; kb < nb; kb++) {
                const int8_t *wq = W->q + ((size_t)r * nb + kb) * 32;
                __m256i wlo = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128((const __m128i *)wq));
                __m256i whi = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128((const __m128i *)(wq + 16)));
                float dw = W->d[(size_t)r * nb + kb];
                for (int b = 0; b < B; b++) {
                    int t = t0 + b;
                    const int8_t *aq = A->q + ((size_t)t * nb + kb) * 32;
                    __m256i alo = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128((const __m128i *)aq));
                    __m256i ahi = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128((const __m128i *)(aq + 16)));
                    __m256i p = _mm256_add_epi32(_mm256_madd_epi16(wlo, alo),
                                                 _mm256_madd_epi16(whi, ahi));
                    acc[b] += (dw * A->d[(size_t)t * nb + kb]) *
                              (float)hsum256(p);
                }
            }
            for (int b = 0; b < B; b++)
                out[(size_t)(t0 + b) * rows + r] = acc[b];
        }
}
__attribute__((target("avx2")))
static void k_widen_b4(const Q8 *W, const Q8 *A, float *o, int r, int nb, int T) {
    widen_impl(W, A, o, r, nb, T, 4);
}

static const struct { const char *name; Kernel fn; } VARIANTS[] = {
    {"scalar", k_scalar},
    {"maddubs_b1", k_maddubs_b1},
    {"maddubs_b4", k_maddubs_b4},
    {"maddubs_b8", k_maddubs_b8},
    {"widen_b4", k_widen_b4},
};
#define NV (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]))

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void loadavg(char *buf, size_t n) {
    FILE *f = fopen("/proc/loadavg", "r");
    if (f && fgets(buf, (int)n, f)) buf[strcspn(buf, "\n")] = 0;
    else snprintf(buf, n, "?");
    if (f) fclose(f);
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    double tmp[64];
    memcpy(tmp, v, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_double);
    return tmp[n / 2];
}

static volatile double sink;

static int check_shape(const char *label, int rows, int cols, int T, int edge,
                       int bench) {
    int nb = cols / 32;
    Q8 W = make_q8(rows * nb, edge);
    Q8 A = make_q8(T * nb, edge);
    size_t nout = (size_t)T * rows;
    float *ref = malloc(nout * 4), *out = malloc(nout * 4);
    ref_aos(&W, &A, ref, rows, nb, T);
    printf("== %s rows=%d cols=%d T=%d%s ==\n", label, rows, cols, T,
           edge ? " EDGE" : "");
    int fails = 0;
    for (int v = 0; v < NV; v++) {
        memset(out, 0xA5, nout * 4);
        VARIANTS[v].fn(&W, &A, out, rows, nb, T);
        size_t mism = 0;
        for (size_t i = 0; i < nout; i++)
            if (memcmp(&out[i], &ref[i], 4)) mism++;
        printf("exact %-12s mismatches=%zu/%zu %s\n", VARIANTS[v].name,
               mism, nout, mism == 0 ? "BIT-IDENTICAL" : "DIFFERS");
        if (!edge && mism) fails++;
        if (edge && mism && strcmp(VARIANTS[v].name, "scalar") == 0) fails++;
        if (edge && mism && strcmp(VARIANTS[v].name, "widen_b4") == 0) fails++;
    }
    if (!edge) { // f64 oracle semantics on sampled outputs
        double maxdiff = 0, maxref = 0;
        for (int s = 0; s < 256; s++) {
            int t = (int)(rnd() % (uint32_t)T), r = (int)(rnd() % (uint32_t)rows);
            double o = oracle_f64(&W, &A, r, t, nb);
            double d = fabs(o - ref[(size_t)t * rows + r]);
            if (d > maxdiff) maxdiff = d;
            if (fabs(o) > maxref) maxref = fabs(o);
        }
        printf("f64-oracle sampled256 max_abs_diff=%.3g max_abs_ref=%.3g "
               "ratio=%.3g\n", maxdiff, maxref, maxdiff / maxref);
        if (maxdiff / maxref >= 1e-5) fails++;
    }
    if (bench) {
        const int ROUNDS = 7;
        double rate[NV][7];
        char la[128];
        loadavg(la, sizeof la);
        printf("loadavg before: %s\n", la);
        for (int round = 0; round < ROUNDS; round++) {
            for (int k = 0; k < NV; k++) {
                int v = (k + round) % NV; // rotate order each round
                double t0 = now_s();
                VARIANTS[v].fn(&W, &A, out, rows, nb, T);
                double dt = now_s() - t0;
                sink += out[0] + out[nout - 1];
                rate[v][round] = (double)rows * cols * T / dt / 1e9;
            }
        }
        loadavg(la, sizeof la);
        printf("loadavg after: %s\n", la);
        for (int v = 0; v < NV; v++) {
            double vs_scalar[7], vs_b4[7];
            for (int round = 0; round < ROUNDS; round++) {
                vs_scalar[round] = rate[v][round] / rate[0][round];
                vs_b4[round] = rate[v][round] / rate[2][round];
            }
            double mn = rate[v][0], mx = rate[v][0];
            for (int round = 1; round < ROUNDS; round++) {
                if (rate[v][round] < mn) mn = rate[v][round];
                if (rate[v][round] > mx) mx = rate[v][round];
            }
            printf("%-12s Gelem/s median=%.2f [%.2f..%.2f] "
                   "paired_vs_scalar=%.3f paired_vs_maddubs_b4=%.3f\n",
                   VARIANTS[v].name, median(rate[v], ROUNDS), mn, mx,
                   median(vs_scalar, ROUNDS), median(vs_b4, ROUNDS));
        }
    }
    free(ref); free(out); free_q8(&W); free_q8(&A);
    return fails;
}

int main(void) {
    if (!__builtin_cpu_supports("avx2")) {
        printf("no AVX2 on this host; abort\n");
        return 2;
    }
    int fails = 0;
    fails += check_shape("edge", 8, 64, 8, 1, 0);
    fails += check_shape("A attn-q-like", 2048, 1024, 128, 0, 1);
    fails += check_shape("B ffn-down-like", 1024, 3072, 128, 0, 1);
    printf("sink=%f\n%s\n", (double)sink,
           fails ? "GATE FAIL" : "GATE PASS (exactness; speed in README)");
    return fails ? 1 : 0;
}
