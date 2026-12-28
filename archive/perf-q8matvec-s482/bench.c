/* s482 Q8_0 matvec engine candidate: decode matvec consuming the
 * shipped engine's Q8K activations (per-256 d + i8 qs[256] + bsums,
 * bsums unread as with Q6_K), raw AoS Q8_0 weights (f16 d + i8
 * qs[32], 34 B/block) vs SoA scale-split. AVX2 widen form (s440
 * winner), multi-row blocking sharing act load+widen. Synthetic
 * only, no VNNI. Epilogue per 32-block, block order per row:
 * acc += (d_w * d_act) * (float)S, S exact i32 dot. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 32);
}
static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) { /* subnormal/zero: synthetic scales are normal, keep exact-ish */
        if (man == 0) bits = sign;
        else { float f = (float)man * 5.9604645e-8f; /* 2^-24 */
               bits = sign | (((union { float f; uint32_t u; }){f}).u & 0x7fffffffu); }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    return ((union { uint32_t u; float f; }){bits}).f;
}
static uint16_t f32_to_f16(float f) {
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0);
}

/* Engine Q8K layout mirror: d, qs[256], bsums[16] (bsums unread). */
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;

/* exact i32 dot of 32 i8 x i8, widen form */
static inline int32_t dot32_widen(const int8_t *w, const __m256i a_lo,
                                  const __m256i a_hi) {
    __m128i w0 = _mm_loadu_si128((const __m128i *)w);
    __m128i w1 = _mm_loadu_si128((const __m128i *)(w + 16));
    __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0), a_lo);
    __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1), a_hi);
    __m256i s = _mm256_add_epi32(p0, p1);
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i v = _mm_add_epi32(lo, hi);
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1));
    return _mm_cvtsi128_si32(v);
}
static inline void act_widen(const int8_t *a, __m256i *lo, __m256i *hi) {
    *lo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a));
    *hi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + 16)));
}

/* scalar AoS reference (oracle) */
static void matvec_ref(const uint8_t *w, const Q8K *acts, float *y,
                       int rows, int cols) {
    int blocks = cols / 32;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint8_t *row = w + (size_t)r * blocks * 34;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = row + (size_t)b * 34;
            float dw = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            const int8_t *qw = (const int8_t *)(blk + 2);
            const int8_t *qa = acts[b >> 3].qs + (b & 7) * 32;
            int32_t S = 0;
            for (int i = 0; i < 32; i++) S += (int32_t)qw[i] * qa[i];
            acc += (dw * acts[b >> 3].d) * (float)S;
        }
        y[r] = acc;
    }
}

/* multi-row widen, raw AoS; R compile-time, tail via R=1 groups */
#define DEF_R(R)                                                       \
static void matvec_r##R(const uint8_t *w, const Q8K *acts, float *y,   \
                        int rows, int cols) {                          \
    int blocks = cols / 32;                                            \
    int r = 0;                                                         \
    for (; r + R <= rows; r += R) {                                    \
        float acc[R] = {0};                                            \
        for (int b = 0; b < blocks; b++) {                             \
            __m256i a_lo, a_hi;                                        \
            act_widen(acts[b >> 3].qs + (b & 7) * 32, &a_lo, &a_hi);   \
            float da = acts[b >> 3].d;                                 \
            for (int k = 0; k < R; k++) {                              \
                const uint8_t *blk = w + ((size_t)(r + k) * blocks + b) * 34; \
                float dw = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8))); \
                int32_t S = dot32_widen((const int8_t *)(blk + 2), a_lo, a_hi); \
                acc[k] += (dw * da) * (float)S;                        \
            }                                                          \
        }                                                              \
        for (int k = 0; k < R; k++) y[r + k] = acc[k];                 \
    }                                                                  \
    if (r < rows) matvec_r1(w + (size_t)r * blocks * 34, acts, y + r,   \
                            rows - r, cols);                           \
}
static void matvec_r1(const uint8_t *w, const Q8K *acts, float *y,
                      int rows, int cols);
DEF_R(1) DEF_R(2) DEF_R(4) DEF_R(8)

/* SoA scale-split, R=4: codes rows*blocks*32, scales f32 rows*blocks */
static void matvec_soa_r4(const int8_t *codes, const float *scales,
                          const Q8K *acts, float *y, int rows, int cols) {
    int blocks = cols / 32, r = 0;
    for (; r + 4 <= rows; r += 4) {
        float acc[4] = {0};
        for (int b = 0; b < blocks; b++) {
            __m256i a_lo, a_hi;
            act_widen(acts[b >> 3].qs + (b & 7) * 32, &a_lo, &a_hi);
            float da = acts[b >> 3].d;
            for (int k = 0; k < 4; k++) {
                size_t idx = (size_t)(r + k) * blocks + b;
                int32_t S = dot32_widen(codes + idx * 32, a_lo, a_hi);
                acc[k] += (scales[idx] * da) * (float)S;
            }
        }
        for (int k = 0; k < 4; k++) y[r + k] = acc[k];
    }
    for (; r < rows; r++) { /* scalar tail, same epilogue order */
        float acc = 0.0f;
        for (int b = 0; b < blocks; b++) {
            __m256i a_lo, a_hi;
            act_widen(acts[b >> 3].qs + (b & 7) * 32, &a_lo, &a_hi);
            size_t idx = (size_t)r * blocks + b;
            int32_t S = dot32_widen(codes + idx * 32, a_lo, a_hi);
            acc += (scales[idx] * acts[b >> 3].d) * (float)S;
        }
        y[r] = acc;
    }
}

typedef struct { const char *name; int rows, cols, reps; } Shape;
typedef void (*Kernel)(const void *, const Q8K *, float *, int, int);
static const uint8_t *g_w; static const int8_t *g_codes;
static const float *g_scales;
static void k_r1(const void *p, const Q8K *a, float *y, int r, int c) { (void)p; matvec_r1(g_w, a, y, r, c); }
static void k_r2(const void *p, const Q8K *a, float *y, int r, int c) { (void)p; matvec_r2(g_w, a, y, r, c); }
static void k_r4(const void *p, const Q8K *a, float *y, int r, int c) { (void)p; matvec_r4(g_w, a, y, r, c); }
static void k_r8(const void *p, const Q8K *a, float *y, int r, int c) { (void)p; matvec_r8(g_w, a, y, r, c); }
static void k_soa(const void *p, const Q8K *a, float *y, int r, int c) { (void)p; matvec_soa_r4(g_codes, g_scales, a, y, r, c); }

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(void) {
    double load[3]; getloadavg(load, 3);
    printf("loadavg before %.2f %.2f %.2f\n", load[0], load[1], load[2]);
    const Shape shapes[] = {
        {"gate/up", 3072, 1024, 120}, {"q", 2048, 1024, 160},
        {"down", 1024, 3072, 120},    {"o", 1024, 2048, 160},
        {"stream", 65536, 1024, 6},
    };
    const char *vnames[] = {"r1", "r2", "r4", "r8", "soa_r4"};
    Kernel kernels[] = {k_r1, k_r2, k_r4, k_r8, k_soa};
    const int NV = 5, ROUNDS = 9;
    double sink = 0;
    int exact_fail = 0;

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        int rows = shapes[si].rows, cols = shapes[si].cols;
        int blocks = cols / 32, ablocks = cols / 256;
        uint8_t *w = malloc((size_t)rows * blocks * 34);
        int8_t *codes = malloc((size_t)rows * blocks * 32);
        float *scales = malloc((size_t)rows * blocks * sizeof(float));
        Q8K *acts = calloc(ablocks, sizeof(Q8K));
        float *x = malloc(cols * sizeof(float));
        float *yref = malloc(rows * sizeof(float));
        float *y = malloc(rows * sizeof(float));
        rng_state = 0x1234567ULL + si * 99991ULL;
        for (int i = 0; i < cols; i++)
            x[i] = (float)((int)(rnd() % 20001) - 10000) / 10000.0f;
        for (int b = 0; b < ablocks; b++) { /* ggml-style Q8K quantize */
            float amax = 0;
            for (int i = 0; i < 256; i++) amax = fmaxf(amax, fabsf(x[b * 256 + i]));
            acts[b].d = amax / 127.0f;
            for (int i = 0; i < 256; i++) {
                int q = (int)lrintf(x[b * 256 + i] / acts[b].d);
                acts[b].qs[i] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
            }
        }
        double t0 = now_s();
        for (size_t i = 0; i < (size_t)rows * blocks; i++) {
            float dw = 0.0005f + (rnd() % 1500) * 1e-6f;
            uint16_t h = f32_to_f16(dw);
            w[i * 34] = h & 0xff; w[i * 34 + 1] = h >> 8;
            scales[i] = f16_to_f32(h);
            for (int j = 0; j < 32; j++) {
                int8_t q = (int8_t)((int)(rnd() % 256) - 128); /* full range incl -128 */
                w[i * 34 + 2 + j] = (uint8_t)q; codes[i * 32 + j] = q;
            }
        }
        double gen_s = now_s() - t0;
        /* repack-only price: AoS -> SoA from the packed form */
        t0 = now_s();
        for (size_t i = 0; i < (size_t)rows * blocks; i++) {
            scales[i] = f16_to_f32((uint16_t)(w[i * 34] | (w[i * 34 + 1] << 8)));
            memcpy(codes + i * 32, w + i * 34 + 2, 32);
        }
        double repack_ms = (now_s() - t0) * 1e3;
        g_w = w; g_codes = codes; g_scales = scales;

        matvec_ref(w, acts, yref, rows, cols);
        printf("\n== %s %dx%d packed %.2f MiB gen %.2fs repack %.2f ms ==\n",
               shapes[si].name, rows, cols,
               (double)rows * blocks * 34 / 1048576.0, gen_s, repack_ms);
        for (int v = 0; v < NV; v++) {
            memset(y, 0xA5, rows * sizeof(float));
            kernels[v](NULL, acts, y, rows, cols);
            int bad = memcmp(y, yref, rows * sizeof(float)) != 0;
            int nbad = 0;
            for (int r = 0; r < rows; r++)
                if (memcmp(&y[r], &yref[r], 4)) nbad++;
            printf("exact %-6s %s (%d/%d differ)\n", vnames[v],
                   bad ? "FAIL" : "bit-identical", nbad, rows);
            exact_fail += bad;
        }
        /* f64 oracle + RMS vs f32 dequant matvec, sampled rows */
        double maxrel = 0, num = 0, den = 0, maxabsdiff = 0, maxabsref = 0;
        int step = rows > 512 ? rows / 512 : 1;
        for (int r = 0; r < rows; r += step) {
            double y64 = 0, y32 = 0;
            for (int b = 0; b < blocks; b++) {
                const uint8_t *blk = w + ((size_t)r * blocks + b) * 34;
                double dw = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
                for (int i = 0; i < 32; i++) {
                    double wv = dw * (int8_t)blk[2 + i];
                    y64 += wv * (double)acts[b >> 3].d * acts[b >> 3].qs[(b & 7) * 32 + i];
                    y32 += wv * x[b * 32 + i];
                }
            }
            double rel = fabs(y64 - yref[r]) / (fabs(y64) + 1e-30);
            if (rel > maxrel) maxrel = rel;
            if (fabs(y64-yref[r]) > maxabsdiff) maxabsdiff = fabs(y64-yref[r]);
            if (fabs(y64) > maxabsref) maxabsref = fabs(y64);
            num += (yref[r] - y32) * (yref[r] - y32); den += y32 * y32;
        }
        printf("f64 oracle max rel err %.3g, max-abs-diff/max-abs-ref %.3g; RMS rel vs f32 dequant %.4f%%\n",
               maxrel, maxabsdiff / maxabsref, 100.0 * sqrt(num / den));

        /* interleaved rotated bench */
        double times[5][9];
        for (int rd = 0; rd < ROUNDS; rd++) {
            for (int vi = 0; vi < NV; vi++) {
                int v = (vi + rd) % NV;
                double s = now_s();
                for (int rep = 0; rep < shapes[si].reps; rep++)
                    kernels[v](NULL, acts, y, rows, cols);
                times[v][rd] = (now_s() - s) / shapes[si].reps;
                sink += y[0] + y[rows - 1];
            }
        }
        double elems = (double)rows * cols;
        double med[5];
        for (int v = 0; v < NV; v++) {
            double tmp[9]; memcpy(tmp, times[v], sizeof(tmp));
            med[v] = median(tmp, ROUNDS);
            /* paired ratios vs r1 (v=0) and vs r4 (v=2), same round */
            double pr1[9], pr4[9];
            for (int rd = 0; rd < ROUNDS; rd++) {
                pr1[rd] = times[0][rd] / times[v][rd];
                pr4[rd] = times[2][rd] / times[v][rd];
            }
            double best = times[v][0];
            for (int rd = 1; rd < ROUNDS; rd++)
                if (times[v][rd] < best) best = times[v][rd];
            printf("%-6s median %8.3f best %8.3f Gelem/s (%7.3f GB/s packed) "
                   "paired vs r1 %.3fx vs r4 %.3fx\n",
                   vnames[v], elems / med[v] / 1e9, elems / best / 1e9,
                   elems * 1.0625 / med[v] / 1e9,
                   median(pr1, ROUNDS), median(pr4, ROUNDS));
        }
        free(w); free(codes); free(scales); free(acts); free(x);
        free(yref); free(y);
    }

    /* edge + tail exactness: crafted extremes, odd rows */
    {
        int rows = 37, cols = 256, blocks = cols / 32;
        uint8_t *w = malloc((size_t)rows * blocks * 34);
        int8_t *codes = malloc((size_t)rows * blocks * 32);
        float *scales = malloc((size_t)rows * blocks * sizeof(float));
        Q8K *acts = calloc(1, sizeof(Q8K));
        float *yref = malloc(rows * sizeof(float));
        float *y = malloc(rows * sizeof(float));
        const int8_t pat[4] = {-128, 127, 0, -1};
        acts[0].d = 0.0078125f;
        for (int i = 0; i < 256; i++) acts[0].qs[i] = pat[i & 3] == 127 ? -128 : pat[i & 3];
        for (size_t i = 0; i < (size_t)rows * blocks; i++) {
            uint16_t h = (i % 5 == 0) ? 0 : f32_to_f16(0.001f * (1 + (i % 7)));
            w[i * 34] = h & 0xff; w[i * 34 + 1] = h >> 8;
            scales[i] = f16_to_f32(h);
            for (int j = 0; j < 32; j++) {
                int8_t q = pat[(i + j) & 3];
                w[i * 34 + 2 + j] = (uint8_t)q; codes[i * 32 + j] = q;
            }
        }
        g_w = w; g_codes = codes; g_scales = scales;
        matvec_ref(w, acts, yref, rows, cols);
        printf("\n== edge 37x256 (qs -128/127/0, zero scales, row tails) ==\n");
        for (int v = 0; v < NV; v++) {
            kernels[v](NULL, acts, y, rows, cols);
            int bad = memcmp(y, yref, rows * sizeof(float)) != 0;
            printf("exact %-6s %s\n", vnames[v], bad ? "FAIL" : "bit-identical");
            exact_fail += bad;
        }
        free(w); free(codes); free(scales); free(acts); free(yref); free(y);
    }
    getloadavg(load, 3);
    printf("\nloadavg after %.2f %.2f %.2f  sink %.4f  EXACT %s\n",
           load[0], load[1], load[2], sink, exact_fail ? "FAIL" : "PASS");
    return exact_fail != 0;
}
