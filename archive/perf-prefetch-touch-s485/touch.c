// s485 prefetch touch (early-load) decode sweep [VM t1]:
// Q4 r64-nib + Q6 r32-i8 shipped SoA layouts, AVX2 op shape
// (widen i16, vpmullw, i16 acc, i32/f32 epilogue), touch =
// early load once per j-step sunk off-output. See README.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static uint64_t rng_state = 0x485485485485485ULL;
static uint64_t rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17; return rng_state;
}
static double cpu_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void *xalloc(size_t n) {
    void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    if (!p) { fprintf(stderr, "oom %zu\n", n); exit(1); }
    return p;
}
typedef struct { int8_t qs[256]; int16_t bsums[16]; float d; } Act;
static Act *make_acts(int blocks) {
    Act *a = xalloc(sizeof(Act) * blocks);
    for (int b = 0; b < blocks; b++) {
        for (int i = 0; i < 256; i++)
            a[b].qs[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += a[b].qs[j * 16 + k];
            a[b].bsums[j] = (int16_t)s;
        }
        a[b].d = 0.001f * (1 + (rnd() % 97));
    }
    return a;
}
static inline void widen_u8_32(const uint8_t *p, __m256i o[2]) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    o[0] = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v));
    o[1] = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1));
}
static inline void widen_i8_32(const int8_t *p, __m256i o[2]) {
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    o[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v));
    o[1] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
}
static inline void widen16_32(const __m256i in[2], __m256i o[4]) {
    o[0] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(in[0]));
    o[1] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(in[0], 1));
    o[2] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(in[1]));
    o[3] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(in[1], 1));
}
static inline void load_f32_32(const float *p, __m256 o[4]) {
    for (int i = 0; i < 4; i++) o[i] = _mm256_loadu_ps(p + i * 8);
}

// Modes: 0 none; 1..6 t1B d=1,2,4,8,16,32 lines; 7 t8B d8;
// 8 t32B d8; 9 t1B d8 + meta; 10 prefetcht0 d8.
static const int MODE_D[11] = {0,1,2,4,8,16,32,8,8,8,8};
#define TOUCH_MAIN(MODE, base, sink) do { \
    if (MODE >= 1 && MODE <= 6) \
        sink += (base)[MODE_D[MODE] * 64]; \
    else if (MODE == 7) { uint64_t v; \
        memcpy(&v, (base) + 8 * 64, 8); sink += v; } \
    else if (MODE == 8) { __m256i v = _mm256_loadu_si256( \
        (const __m256i *)((base) + 8 * 64)); \
        sink += (uint64_t)_mm_extract_epi64( \
            _mm256_castsi256_si128(v), 0); } \
    else if (MODE == 9) sink += (base)[8 * 64]; \
    else if (MODE == 10) \
        _mm_prefetch((const char *)((base) + 8 * 64), _MM_HINT_T0); \
    else if (MODE == 11) sinkr[j & 7] += (base)[8 * 64]; \
} while (0)

// ---------------- Q4 r64-nib ----------------
typedef struct {
    const uint8_t *u, *sc, *mn; const float *d, *dm;
    int rows, blocks;
} Q4Lay;
#define Q4_KERNEL(NAME, MODE) \
__attribute__((noinline)) \
static uint64_t NAME(const Q4Lay *L, const Act *acts, float *out) { \
    uint64_t sink = 0, sinkr[8] = {0}; \
    int groups = L->rows / 64, B = L->blocks; \
    const __m256i mask15 = _mm256_set1_epi16(0x0f); \
    for (int rg = 0; rg < groups; rg++) { \
        __m256 oe[4], oo[4]; \
        for (int i = 0; i < 4; i++) oe[i] = oo[i] = _mm256_setzero_ps(); \
        for (int b = 0; b < B; b++) { \
            size_t idx = (size_t)(rg * B + b); \
            const uint8_t *u = L->u + idx * 8192; \
            const uint8_t *sc = L->sc + idx * 512; \
            const uint8_t *mn = L->mn + idx * 512; \
            __m256i se[4], so[4], me[4], mo[4]; \
            for (int i = 0; i < 4; i++) \
                se[i] = so[i] = me[i] = mo[i] = _mm256_setzero_si256(); \
            for (int j = 0; j < 8; j++) { \
                TOUCH_MAIN(MODE, u + j * 1024, sink); \
                if (MODE == 9) { \
                    sink += sc[(j + 1) * 64] + mn[(j + 1) * 64] \
                        + ((const uint8_t *)L->d)[idx * 256 + 64] \
                        + ((const uint8_t *)L->dm)[idx * 256 + 64]; \
                } \
                __m256i ae[2], be[2], ao[2], bo[2]; \
                for (int i = 0; i < 2; i++) \
                    ae[i] = be[i] = ao[i] = bo[i] = _mm256_setzero_si256(); \
                for (int half = 0; half < 2; half++) \
                    for (int k = 0; k < 16; k++) { \
                        int pos = j * 32 + half * 16 + k; \
                        __m256i w[2]; \
                        widen_u8_32(u + pos * 32, w); \
                        __m256i q = _mm256_set1_epi16(acts[b].qs[pos]); \
                        for (int i = 0; i < 2; i++) { \
                            __m256i e = _mm256_and_si256(w[i], mask15); \
                            __m256i o = _mm256_srli_epi16(w[i], 4); \
                            if (half == 0) { \
                                ae[i] = _mm256_add_epi16(ae[i], \
                                    _mm256_mullo_epi16(e, q)); \
                                ao[i] = _mm256_add_epi16(ao[i], \
                                    _mm256_mullo_epi16(o, q)); \
                            } else { \
                                be[i] = _mm256_add_epi16(be[i], \
                                    _mm256_mullo_epi16(e, q)); \
                                bo[i] = _mm256_add_epi16(bo[i], \
                                    _mm256_mullo_epi16(o, q)); \
                            } \
                        } \
                    } \
                __m256i sce16[2], sco16[2], mne16[2], mno16[2]; \
                widen_u8_32(sc + j * 64, sce16); \
                widen_u8_32(sc + j * 64 + 32, sco16); \
                widen_u8_32(mn + j * 64, mne16); \
                widen_u8_32(mn + j * 64 + 32, mno16); \
                __m256i sce[4], sco[4], mne[4], mno[4]; \
                widen16_32(sce16, sce); widen16_32(sco16, sco); \
                widen16_32(mne16, mne); widen16_32(mno16, mno); \
                __m256i ae32[4], be32[4], ao32[4], bo32[4]; \
                widen16_32(ae, ae32); widen16_32(be, be32); \
                widen16_32(ao, ao32); widen16_32(bo, bo32); \
                __m256i bs = _mm256_set1_epi32( \
                    acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1]); \
                for (int i = 0; i < 4; i++) { \
                    se[i] = _mm256_add_epi32(se[i], _mm256_mullo_epi32( \
                        _mm256_add_epi32(ae32[i], be32[i]), sce[i])); \
                    so[i] = _mm256_add_epi32(so[i], _mm256_mullo_epi32( \
                        _mm256_add_epi32(ao32[i], bo32[i]), sco[i])); \
                    me[i] = _mm256_add_epi32(me[i], \
                        _mm256_mullo_epi32(mne[i], bs)); \
                    mo[i] = _mm256_add_epi32(mo[i], \
                        _mm256_mullo_epi32(mno[i], bs)); \
                } \
            } \
            const float *dp = L->d + idx * 64; \
            const float *dmp = L->dm + idx * 64; \
            __m256 de[4], do_[4], dme[4], dmo[4]; \
            load_f32_32(dp, de); load_f32_32(dp + 32, do_); \
            load_f32_32(dmp, dme); load_f32_32(dmp + 32, dmo); \
            __m256 ad = _mm256_set1_ps(acts[b].d); \
            for (int i = 0; i < 4; i++) { \
                __m256 te = _mm256_sub_ps( \
                    _mm256_mul_ps(de[i], _mm256_cvtepi32_ps(se[i])), \
                    _mm256_mul_ps(dme[i], _mm256_cvtepi32_ps(me[i]))); \
                __m256 to = _mm256_sub_ps( \
                    _mm256_mul_ps(do_[i], _mm256_cvtepi32_ps(so[i])), \
                    _mm256_mul_ps(dmo[i], _mm256_cvtepi32_ps(mo[i]))); \
                oe[i] = _mm256_add_ps(oe[i], _mm256_mul_ps(ad, te)); \
                oo[i] = _mm256_add_ps(oo[i], _mm256_mul_ps(ad, to)); \
            } \
        } \
        float le[32], lo[32]; \
        for (int i = 0; i < 4; i++) { \
            _mm256_storeu_ps(le + i * 8, oe[i]); \
            _mm256_storeu_ps(lo + i * 8, oo[i]); \
        } \
        for (int p = 0; p < 32; p++) { \
            out[rg * 64 + 2 * p] = le[p]; \
            out[rg * 64 + 2 * p + 1] = lo[p]; \
        } \
    } \
    for (int i = 0; i < 8; i++) sink += sinkr[i]; \
    return sink; \
}
Q4_KERNEL(q4_m0,0) Q4_KERNEL(q4_m1,1) Q4_KERNEL(q4_m2,2)
Q4_KERNEL(q4_m3,3) Q4_KERNEL(q4_m4,4) Q4_KERNEL(q4_m5,5)
Q4_KERNEL(q4_m6,6) Q4_KERNEL(q4_m7,7) Q4_KERNEL(q4_m8,8)
Q4_KERNEL(q4_m9,9) Q4_KERNEL(q4_m10,10)
Q4_KERNEL(q4_m0b,0) Q4_KERNEL(q4_m5b,5) Q4_KERNEL(q4_m11,11)
typedef uint64_t (*Q4Fn)(const Q4Lay *, const Act *, float *);
static Q4Fn q4_fns[15] = {q4_m0,q4_m1,q4_m2,q4_m3,q4_m4,q4_m5,
    q4_m6,q4_m7,q4_m8,q4_m9,q4_m10,q4_m0,q4_m0b,q4_m5b,q4_m11};

// ---------------- Q6 r32-i8 ----------------
typedef struct {
    const int8_t *c, *sc; const float *d;
    int rows, blocks;
} Q6Lay;
#define Q6_KERNEL(NAME, MODE) \
__attribute__((noinline)) \
static uint64_t NAME(const Q6Lay *L, const Act *acts, float *out) { \
    uint64_t sink = 0, sinkr[8] = {0}; \
    int groups = L->rows / 32, B = L->blocks; \
    for (int rg = 0; rg < groups; rg++) { \
        __m256 o[4]; \
        for (int i = 0; i < 4; i++) o[i] = _mm256_setzero_ps(); \
        for (int b = 0; b < B; b++) { \
            size_t idx = (size_t)(rg * B + b); \
            const int8_t *c = L->c + idx * 8192; \
            const int8_t *sc = L->sc + idx * 512; \
            __m256i t[4]; \
            for (int i = 0; i < 4; i++) t[i] = _mm256_setzero_si256(); \
            for (int j = 0; j < 16; j++) { \
                TOUCH_MAIN(MODE, (const uint8_t *)(c + j * 512), sink); \
                if (MODE == 9) { \
                    sink += (uint8_t)sc[(j + 1) * 32] \
                        + ((const uint8_t *)L->d)[idx * 128 + 64]; \
                } \
                __m256i aa[2], ab[2]; \
                for (int i = 0; i < 2; i++) \
                    aa[i] = ab[i] = _mm256_setzero_si256(); \
                for (int k = 0; k < 16; k += 2) { \
                    __m256i w[2]; \
                    widen_i8_32(c + (j * 16 + k) * 32, w); \
                    __m256i q = _mm256_set1_epi16(acts[b].qs[j*16+k]); \
                    for (int i = 0; i < 2; i++) \
                        aa[i] = _mm256_add_epi16(aa[i], \
                            _mm256_mullo_epi16(w[i], q)); \
                    widen_i8_32(c + (j * 16 + k + 1) * 32, w); \
                    q = _mm256_set1_epi16(acts[b].qs[j*16+k+1]); \
                    for (int i = 0; i < 2; i++) \
                        ab[i] = _mm256_add_epi16(ab[i], \
                            _mm256_mullo_epi16(w[i], q)); \
                } \
                __m256i sc16[2], sc32[4], a32[4], b32[4]; \
                widen_i8_32(sc + j * 32, sc16); \
                widen16_32(sc16, sc32); \
                widen16_32(aa, a32); widen16_32(ab, b32); \
                for (int i = 0; i < 4; i++) \
                    t[i] = _mm256_add_epi32(t[i], _mm256_mullo_epi32( \
                        _mm256_add_epi32(a32[i], b32[i]), sc32[i])); \
            } \
            const float *dp = L->d + idx * 32; \
            __m256 dv[4]; load_f32_32(dp, dv); \
            __m256 ad = _mm256_set1_ps(acts[b].d); \
            for (int i = 0; i < 4; i++) \
                o[i] = _mm256_add_ps(o[i], _mm256_mul_ps( \
                    _mm256_mul_ps(ad, dv[i]), _mm256_cvtepi32_ps(t[i]))); \
        } \
        for (int i = 0; i < 4; i++) \
            _mm256_storeu_ps(out + rg * 32 + i * 8, o[i]); \
    } \
    for (int i = 0; i < 8; i++) sink += sinkr[i]; \
    return sink; \
}
Q6_KERNEL(q6_m0,0) Q6_KERNEL(q6_m1,1) Q6_KERNEL(q6_m2,2)
Q6_KERNEL(q6_m3,3) Q6_KERNEL(q6_m4,4) Q6_KERNEL(q6_m5,5)
Q6_KERNEL(q6_m6,6) Q6_KERNEL(q6_m7,7) Q6_KERNEL(q6_m8,8)
Q6_KERNEL(q6_m9,9) Q6_KERNEL(q6_m10,10)
Q6_KERNEL(q6_m0b,0) Q6_KERNEL(q6_m5b,5) Q6_KERNEL(q6_m11,11)
typedef uint64_t (*Q6Fn)(const Q6Lay *, const Act *, float *);
static Q6Fn q6_fns[15] = {q6_m0,q6_m1,q6_m2,q6_m3,q6_m4,q6_m5,
    q6_m6,q6_m7,q6_m8,q6_m9,q6_m10,q6_m0,q6_m0b,q6_m5b,q6_m11};

static const char *NAMES[15] = {"none","t1B-d1","t1B-d2","t1B-d4",
    "t1B-d8","t1B-d16","t1B-d32","t8B-d8","t32B-d8","t1B-d8+meta",
    "pf-d8","noneAA","noneB","t1B-d16B","t1B-d8-rot8"};
#define NV 15
#define PAD 8192

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n/2] : 0.5 * (v[n/2-1] + v[n/2]);
}

// Scalar oracles (double accum), first group only.
static double q4_oracle(const Q4Lay *L, const Act *acts, int row) {
    int p = row / 2, odd = row & 1;
    double acc = 0;
    for (int b = 0; b < L->blocks; b++) {
        const uint8_t *u = L->u + (size_t)b * 8192;
        const uint8_t *sc = L->sc + (size_t)b * 512;
        const uint8_t *mn = L->mn + (size_t)b * 512;
        long se = 0, me = 0;
        for (int j = 0; j < 8; j++) {
            long raw = 0;
            for (int pos = j * 32; pos < j * 32 + 32; pos++) {
                uint8_t byte = u[pos * 32 + p];
                int nib = odd ? byte >> 4 : byte & 15;
                raw += (long)nib * acts[b].qs[pos];
            }
            se += raw * sc[j * 64 + (odd ? 32 : 0) + p];
            me += (long)mn[j * 64 + (odd ? 32 : 0) + p]
                * (acts[b].bsums[2*j] + acts[b].bsums[2*j+1]);
        }
        double d = L->d[(size_t)b * 64 + (odd ? 32 : 0) + p];
        double dm = L->dm[(size_t)b * 64 + (odd ? 32 : 0) + p];
        acc += acts[b].d * (d * (double)se - dm * (double)me);
    }
    return acc;
}
static double q6_oracle(const Q6Lay *L, const Act *acts, int row) {
    double acc = 0;
    for (int b = 0; b < L->blocks; b++) {
        const int8_t *c = L->c + (size_t)b * 8192;
        const int8_t *sc = L->sc + (size_t)b * 512;
        long t = 0;
        for (int j = 0; j < 16; j++) {
            long raw = 0;
            for (int pos = j * 16; pos < j * 16 + 16; pos++)
                raw += (long)c[pos * 32 + row] * acts[b].qs[pos];
            t += raw * sc[j * 32 + row];
        }
        acc += acts[b].d * (double)L->d[(size_t)b * 32 + row] * (double)t;
    }
    return acc;
}

static int total_bad = 0;

static void run_q4(int rows, int blocks, int reps, int rounds,
                   const char *label) {
    size_t nb = (size_t)(rows / 64) * blocks;
    size_t nu = nb * 8192, nmeta = nb * 512, nd = nb * 256;
    uint8_t *u = xalloc(nu + PAD), *sc = xalloc(nmeta + PAD);
    uint8_t *mn = xalloc(nmeta + PAD);
    float *d = xalloc(nd + PAD), *dm = xalloc(nd + PAD);
    memset(u, 0, nu + PAD); memset(sc, 0, nmeta + PAD);
    memset(mn, 0, nmeta + PAD);
    memset(d, 0, nd + PAD); memset(dm, 0, nd + PAD);
    for (size_t i = 0; i < nu; i++) u[i] = (uint8_t)rnd();
    for (size_t i = 0; i < nmeta; i++) {
        sc[i] = (uint8_t)(rnd() % 64); mn[i] = (uint8_t)(rnd() % 64);
    }
    for (size_t i = 0; i < nb * 64; i++) {
        d[i] = 0.0001f * (1 + (rnd() % 211));
        dm[i] = 0.0001f * (rnd() % 211);
    }
    Q4Lay lay = {u, sc, mn, d, dm, rows, blocks};
    // AA copy
    uint8_t *u2 = xalloc(nu + PAD), *sc2 = xalloc(nmeta + PAD);
    uint8_t *mn2 = xalloc(nmeta + PAD);
    float *d2 = xalloc(nd + PAD), *dm2 = xalloc(nd + PAD);
    memcpy(u2, u, nu + PAD); memcpy(sc2, sc, nmeta + PAD);
    memcpy(mn2, mn, nmeta + PAD);
    memcpy(d2, d, nd + PAD); memcpy(dm2, dm, nd + PAD);
    Q4Lay layAA = {u2, sc2, mn2, d2, dm2, rows, blocks};
    Act *acts = make_acts(blocks);
    float *ref = xalloc(rows * 4), *out = xalloc(rows * 4);
    uint64_t sinks[NV];
    sinks[0] = q4_fns[0](&lay, acts, ref);
    double maxrel = 0;
    for (int r = 0; r < 64; r++) {
        double o = q4_oracle(&lay, acts, r);
        double rel = fabs(o - ref[r]) / (fabs(o) + 1e-9);
        if (rel > maxrel) maxrel = rel;
    }
    printf("Q4 %s %dx%d oracle_maxrel=%.3g\n", label, rows,
           blocks * 256, maxrel);
    if (maxrel > 1e-4) total_bad++;
    for (int v = 1; v < NV; v++) {
        memset(out, 0xA5, rows * 4);
        sinks[v] = (v == 11) ? q4_fns[0](&layAA, acts, out)
                             : q4_fns[v](&lay, acts, out);
        int bad = memcmp(ref, out, rows * 4) != 0;
        printf("Q4 %s exact %-12s %s sink=%llu\n", label, NAMES[v],
               bad ? "MISMATCH" : "ok",
               (unsigned long long)sinks[v]);
        total_bad += bad;
    }
    double *times[NV], *ratio[NV];
    for (int v = 0; v < NV; v++) {
        times[v] = xalloc(rounds * 8); ratio[v] = xalloc(rounds * 8);
    }
    for (int r = 0; r < rounds; r++) {
        double t0 = 0;
        for (int k = 0; k < NV; k++) {
            int v = (k + r) % NV;
            double s = cpu_now();
            uint64_t sk = 0;
            for (int rep = 0; rep < reps; rep++)
                sk += (v == 11) ? q4_fns[0](&layAA, acts, out)
                                : q4_fns[v](&lay, acts, out);
            double el = cpu_now() - s;
            if (sk == 0xdeadbeefULL) printf("x\n");
            times[v][r] = el;
            if (v == 0) t0 = el;
        }
        for (int v = 0; v < NV; v++) ratio[v][r] = t0 / times[v][r];
    }
    double bytes = (double)(nu + 2 * nmeta + 2 * nd);
    for (int v = 0; v < NV; v++) {
        double tm[64], rt[64];
        memcpy(tm, times[v], rounds * 8);
        memcpy(rt, ratio[v], rounds * 8);
        printf("Q4 %s %-12s med_ms=%.3f GBps=%.2f paired=%.4f\n",
               label, NAMES[v], median(tm, rounds) * 1e3 / reps,
               bytes * reps / median(tm, rounds) / 1e9,
               median(rt, rounds));
    }
    free(u); free(sc); free(mn); free(d); free(dm);
    free(u2); free(sc2); free(mn2); free(d2); free(dm2);
    free(acts); free(ref); free(out);
}

static void run_q6(int rows, int blocks, int reps, int rounds,
                   const char *label) {
    size_t nb = (size_t)(rows / 32) * blocks;
    size_t nc = nb * 8192, nmeta = nb * 512, nd = nb * 128;
    int8_t *c = xalloc(nc + PAD), *sc = xalloc(nmeta + PAD);
    float *d = xalloc(nd + PAD);
    memset(c, 0, nc + PAD); memset(sc, 0, nmeta + PAD);
    memset(d, 0, nd + PAD);
    for (size_t i = 0; i < nc; i++)
        c[i] = (int8_t)((int)(rnd() % 64) - 32);
    for (size_t i = 0; i < nmeta; i++)
        sc[i] = (int8_t)((int)(rnd() % 255) - 127);
    for (size_t i = 0; i < nb * 32; i++)
        d[i] = 0.0001f * (1 + (rnd() % 211));
    Q6Lay lay = {c, sc, d, rows, blocks};
    int8_t *c2 = xalloc(nc + PAD), *sc2 = xalloc(nmeta + PAD);
    float *d2 = xalloc(nd + PAD);
    memcpy(c2, c, nc + PAD); memcpy(sc2, sc, nmeta + PAD);
    memcpy(d2, d, nd + PAD);
    Q6Lay layAA = {c2, sc2, d2, rows, blocks};
    Act *acts = make_acts(blocks);
    float *ref = xalloc(rows * 4), *out = xalloc(rows * 4);
    uint64_t sinks[NV];
    sinks[0] = q6_fns[0](&lay, acts, ref);
    double maxrel = 0;
    for (int r = 0; r < 32; r++) {
        double o = q6_oracle(&lay, acts, r);
        double rel = fabs(o - ref[r]) / (fabs(o) + 1e-9);
        if (rel > maxrel) maxrel = rel;
    }
    printf("Q6 %s %dx%d oracle_maxrel=%.3g\n", label, rows,
           blocks * 256, maxrel);
    if (maxrel > 1e-4) total_bad++;
    for (int v = 1; v < NV; v++) {
        memset(out, 0xA5, rows * 4);
        sinks[v] = (v == 11) ? q6_fns[0](&layAA, acts, out)
                             : q6_fns[v](&lay, acts, out);
        int bad = memcmp(ref, out, rows * 4) != 0;
        printf("Q6 %s exact %-12s %s sink=%llu\n", label, NAMES[v],
               bad ? "MISMATCH" : "ok",
               (unsigned long long)sinks[v]);
        total_bad += bad;
    }
    double *times[NV], *ratio[NV];
    for (int v = 0; v < NV; v++) {
        times[v] = xalloc(rounds * 8); ratio[v] = xalloc(rounds * 8);
    }
    for (int r = 0; r < rounds; r++) {
        double t0 = 0;
        for (int k = 0; k < NV; k++) {
            int v = (k + r) % NV;
            double s = cpu_now();
            uint64_t sk = 0;
            for (int rep = 0; rep < reps; rep++)
                sk += (v == 11) ? q6_fns[0](&layAA, acts, out)
                                : q6_fns[v](&lay, acts, out);
            double el = cpu_now() - s;
            if (sk == 0xdeadbeefULL) printf("x\n");
            times[v][r] = el;
            if (v == 0) t0 = el;
        }
        for (int v = 0; v < NV; v++) ratio[v][r] = t0 / times[v][r];
    }
    double bytes = (double)(nc + nmeta + nd);
    for (int v = 0; v < NV; v++) {
        double tm[64], rt[64];
        memcpy(tm, times[v], rounds * 8);
        memcpy(rt, ratio[v], rounds * 8);
        printf("Q6 %s %-12s med_ms=%.3f GBps=%.2f paired=%.4f\n",
               label, NAMES[v], median(tm, rounds) * 1e3 / reps,
               bytes * reps / median(tm, rounds) / 1e9,
               median(rt, rounds));
    }
    free(c); free(sc); free(d); free(c2); free(sc2); free(d2);
    free(acts); free(ref); free(out);
}

int main(void) {
    printf("s485 touch sweep [VM t1] cpu-time paired vs none\n");
    run_q4(57344, 4, 1, 25, "stream");
    run_q6(32768, 4, 1, 25, "stream");
    run_q4(2048, 4, 20, 25, "resident");
    run_q6(1024, 12, 20, 25, "resident");
    printf("TOTAL_BAD=%d\n", total_bad);
    return total_bad != 0;
}
