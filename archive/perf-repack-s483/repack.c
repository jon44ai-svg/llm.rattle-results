// s483 repack layout A/B exact [VM t1]: shipped SoA field
// placement vs single-stream interleaved per-(rg,b) record,
// Q4 r64-nib + Q6 r32-i8 decode matvec, AVX2 op shape of the
// shipped kernels (widen to i16, vpmullw, i16 acc, i32 epi).
// Same values/order; placement only. Lanes 32 = i16[2] /
// i32[4] / f32[4] AVX2 regs. See README hypotheses.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x483483483483483ULL;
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
// i16[2] (32 lanes) -> i32[4]
static inline void widen16_32(const __m256i in[2], __m256i o[4]) {
    o[0] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(in[0]));
    o[1] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(in[0], 1));
    o[2] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(in[1]));
    o[3] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(in[1], 1));
}
static inline void load_f32_32(const float *p, __m256 o[4]) {
    for (int i = 0; i < 4; i++) o[i] = _mm256_loadu_ps(p + i * 8);
}

// ---------------- Q4 r64-nib ----------------
typedef struct {
    const uint8_t *u, *sc, *mn; const float *d, *dm;
    size_t su, ssc, smn, sd, sdm;
    int rows, blocks;
} Q4Lay;

__attribute__((noinline))
static void q4_matvec(const Q4Lay *L, const Act *acts, float *out) {
    int groups = L->rows / 64, B = L->blocks;
    const __m256i mask15 = _mm256_set1_epi16(0x0f);
    for (int rg = 0; rg < groups; rg++) {
        __m256 oe[4], oo[4];
        for (int i = 0; i < 4; i++) oe[i] = oo[i] = _mm256_setzero_ps();
        for (int b = 0; b < B; b++) {
            size_t idx = (size_t)(rg * B + b);
            const uint8_t *u = L->u + idx * L->su;
            const uint8_t *sc = L->sc + idx * L->ssc;
            const uint8_t *mn = L->mn + idx * L->smn;
            __m256i se[4], so[4], me[4], mo[4];
            for (int i = 0; i < 4; i++)
                se[i] = so[i] = me[i] = mo[i] = _mm256_setzero_si256();
            for (int j = 0; j < 8; j++) {
                __m256i ae[2], be[2], ao[2], bo[2];
                for (int i = 0; i < 2; i++)
                    ae[i] = be[i] = ao[i] = bo[i] = _mm256_setzero_si256();
                for (int half = 0; half < 2; half++) {
                    for (int k = 0; k < 16; k++) {
                        int pos = j * 32 + half * 16 + k;
                        __m256i w[2];
                        widen_u8_32(u + pos * 32, w);
                        __m256i q = _mm256_set1_epi16(acts[b].qs[pos]);
                        for (int i = 0; i < 2; i++) {
                            __m256i e = _mm256_and_si256(w[i], mask15);
                            __m256i o = _mm256_srli_epi16(w[i], 4);
                            if (half == 0) {
                                ae[i] = _mm256_add_epi16(ae[i],
                                    _mm256_mullo_epi16(e, q));
                                ao[i] = _mm256_add_epi16(ao[i],
                                    _mm256_mullo_epi16(o, q));
                            } else {
                                be[i] = _mm256_add_epi16(be[i],
                                    _mm256_mullo_epi16(e, q));
                                bo[i] = _mm256_add_epi16(bo[i],
                                    _mm256_mullo_epi16(o, q));
                            }
                        }
                    }
                }
                __m256i sce16[2], sco16[2], mne16[2], mno16[2];
                widen_u8_32(sc + j * 64, sce16);
                widen_u8_32(sc + j * 64 + 32, sco16);
                widen_u8_32(mn + j * 64, mne16);
                widen_u8_32(mn + j * 64 + 32, mno16);
                __m256i sce[4], sco[4], mne[4], mno[4];
                widen16_32(sce16, sce); widen16_32(sco16, sco);
                widen16_32(mne16, mne); widen16_32(mno16, mno);
                __m256i ae32[4], be32[4], ao32[4], bo32[4];
                widen16_32(ae, ae32); widen16_32(be, be32);
                widen16_32(ao, ao32); widen16_32(bo, bo32);
                __m256i bs = _mm256_set1_epi32(
                    acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1]);
                for (int i = 0; i < 4; i++) {
                    se[i] = _mm256_add_epi32(se[i], _mm256_mullo_epi32(
                        _mm256_add_epi32(ae32[i], be32[i]), sce[i]));
                    so[i] = _mm256_add_epi32(so[i], _mm256_mullo_epi32(
                        _mm256_add_epi32(ao32[i], bo32[i]), sco[i]));
                    me[i] = _mm256_add_epi32(me[i],
                        _mm256_mullo_epi32(mne[i], bs));
                    mo[i] = _mm256_add_epi32(mo[i],
                        _mm256_mullo_epi32(mno[i], bs));
                }
            }
            const float *dp = (const float *)((const uint8_t *)L->d
                                              + idx * L->sd);
            const float *dmp = (const float *)((const uint8_t *)L->dm
                                               + idx * L->sdm);
            __m256 de[4], do_[4], dme[4], dmo[4];
            load_f32_32(dp, de); load_f32_32(dp + 32, do_);
            load_f32_32(dmp, dme); load_f32_32(dmp + 32, dmo);
            __m256 ad = _mm256_set1_ps(acts[b].d);
            for (int i = 0; i < 4; i++) {
                __m256 te = _mm256_sub_ps(
                    _mm256_mul_ps(de[i], _mm256_cvtepi32_ps(se[i])),
                    _mm256_mul_ps(dme[i], _mm256_cvtepi32_ps(me[i])));
                __m256 to = _mm256_sub_ps(
                    _mm256_mul_ps(do_[i], _mm256_cvtepi32_ps(so[i])),
                    _mm256_mul_ps(dmo[i], _mm256_cvtepi32_ps(mo[i])));
                oe[i] = _mm256_add_ps(oe[i], _mm256_mul_ps(ad, te));
                oo[i] = _mm256_add_ps(oo[i], _mm256_mul_ps(ad, to));
            }
        }
        float le[32], lo[32];
        for (int i = 0; i < 4; i++) {
            _mm256_storeu_ps(le + i * 8, oe[i]);
            _mm256_storeu_ps(lo + i * 8, oo[i]);
        }
        for (int p = 0; p < 32; p++) {
            out[rg * 64 + 2 * p] = le[p];
            out[rg * 64 + 2 * p + 1] = lo[p];
        }
    }
}

// ---------------- Q6 r32-i8 ----------------
typedef struct {
    const int8_t *c, *sc; const float *d;
    size_t sc_, ssc, sd;
    int rows, blocks;
} Q6Lay;

__attribute__((noinline))
static void q6_matvec(const Q6Lay *L, const Act *acts, float *out) {
    int groups = L->rows / 32, B = L->blocks;
    for (int rg = 0; rg < groups; rg++) {
        __m256 o[4];
        for (int i = 0; i < 4; i++) o[i] = _mm256_setzero_ps();
        for (int b = 0; b < B; b++) {
            size_t idx = (size_t)(rg * B + b);
            const int8_t *c = L->c + idx * L->sc_;
            const int8_t *sc = L->sc + idx * L->ssc;
            __m256i t[4];
            for (int i = 0; i < 4; i++) t[i] = _mm256_setzero_si256();
            for (int j = 0; j < 16; j++) {
                __m256i aa[2], ab[2];
                for (int i = 0; i < 2; i++)
                    aa[i] = ab[i] = _mm256_setzero_si256();
                for (int k = 0; k < 16; k += 2) {
                    __m256i w[2];
                    widen_i8_32(c + (j * 16 + k) * 32, w);
                    __m256i q = _mm256_set1_epi16(acts[b].qs[j * 16 + k]);
                    for (int i = 0; i < 2; i++)
                        aa[i] = _mm256_add_epi16(aa[i],
                            _mm256_mullo_epi16(w[i], q));
                    widen_i8_32(c + (j * 16 + k + 1) * 32, w);
                    q = _mm256_set1_epi16(acts[b].qs[j * 16 + k + 1]);
                    for (int i = 0; i < 2; i++)
                        ab[i] = _mm256_add_epi16(ab[i],
                            _mm256_mullo_epi16(w[i], q));
                }
                __m256i sc16[2], sc32[4], a32[4], b32[4];
                widen_i8_32(sc + j * 32, sc16);
                widen16_32(sc16, sc32);
                widen16_32(aa, a32); widen16_32(ab, b32);
                for (int i = 0; i < 4; i++)
                    t[i] = _mm256_add_epi32(t[i], _mm256_mullo_epi32(
                        _mm256_add_epi32(a32[i], b32[i]), sc32[i]));
            }
            const float *dp = (const float *)((const uint8_t *)L->d
                                              + idx * L->sd);
            __m256 dv[4];
            load_f32_32(dp, dv);
            __m256 ad = _mm256_set1_ps(acts[b].d);
            for (int i = 0; i < 4; i++)
                o[i] = _mm256_add_ps(o[i], _mm256_mul_ps(
                    _mm256_mul_ps(ad, dv[i]), _mm256_cvtepi32_ps(t[i])));
        }
        for (int i = 0; i < 4; i++)
            _mm256_storeu_ps(out + rg * 32 + i * 8, o[i]);
    }
}


// ---- 2pass schedule: raw per-j sums over whole u/c chunk,
// then meta sequentially. Same arithmetic/order, exact. ----
__attribute__((noinline))
static void q4_matvec2p(const Q4Lay *L, const Act *acts, float *out) {
    int groups = L->rows / 64, B = L->blocks;
    const __m256i mask15 = _mm256_set1_epi16(0x0f);
    for (int rg = 0; rg < groups; rg++) {
        __m256 oe[4], oo[4];
        for (int i = 0; i < 4; i++) oe[i] = oo[i] = _mm256_setzero_ps();
        for (int b = 0; b < B; b++) {
            size_t idx = (size_t)(rg * B + b);
            const uint8_t *u = L->u + idx * L->su;
            __m256i raw_e[8][4], raw_o[8][4];
            for (int j = 0; j < 8; j++) {
                __m256i ae[2], be[2], ao[2], bo[2];
                for (int i = 0; i < 2; i++)
                    ae[i] = be[i] = ao[i] = bo[i] = _mm256_setzero_si256();
                for (int half = 0; half < 2; half++)
                    for (int k = 0; k < 16; k++) {
                        int pos = j * 32 + half * 16 + k;
                        __m256i w[2];
                        widen_u8_32(u + pos * 32, w);
                        __m256i q = _mm256_set1_epi16(acts[b].qs[pos]);
                        for (int i = 0; i < 2; i++) {
                            __m256i e = _mm256_and_si256(w[i], mask15);
                            __m256i o = _mm256_srli_epi16(w[i], 4);
                            if (half == 0) {
                                ae[i] = _mm256_add_epi16(ae[i],
                                    _mm256_mullo_epi16(e, q));
                                ao[i] = _mm256_add_epi16(ao[i],
                                    _mm256_mullo_epi16(o, q));
                            } else {
                                be[i] = _mm256_add_epi16(be[i],
                                    _mm256_mullo_epi16(e, q));
                                bo[i] = _mm256_add_epi16(bo[i],
                                    _mm256_mullo_epi16(o, q));
                            }
                        }
                    }
                __m256i ae32[4], be32[4], ao32[4], bo32[4];
                widen16_32(ae, ae32); widen16_32(be, be32);
                widen16_32(ao, ao32); widen16_32(bo, bo32);
                for (int i = 0; i < 4; i++) {
                    raw_e[j][i] = _mm256_add_epi32(ae32[i], be32[i]);
                    raw_o[j][i] = _mm256_add_epi32(ao32[i], bo32[i]);
                }
            }
            const uint8_t *sc = L->sc + idx * L->ssc;
            const uint8_t *mn = L->mn + idx * L->smn;
            __m256i se[4], so[4], me[4], mo[4];
            for (int i = 0; i < 4; i++)
                se[i] = so[i] = me[i] = mo[i] = _mm256_setzero_si256();
            for (int j = 0; j < 8; j++) {
                __m256i sce16[2], sco16[2], mne16[2], mno16[2];
                widen_u8_32(sc + j * 64, sce16);
                widen_u8_32(sc + j * 64 + 32, sco16);
                widen_u8_32(mn + j * 64, mne16);
                widen_u8_32(mn + j * 64 + 32, mno16);
                __m256i sce[4], sco[4], mne[4], mno[4];
                widen16_32(sce16, sce); widen16_32(sco16, sco);
                widen16_32(mne16, mne); widen16_32(mno16, mno);
                __m256i bs = _mm256_set1_epi32(
                    acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1]);
                for (int i = 0; i < 4; i++) {
                    se[i] = _mm256_add_epi32(se[i], _mm256_mullo_epi32(
                        raw_e[j][i], sce[i]));
                    so[i] = _mm256_add_epi32(so[i], _mm256_mullo_epi32(
                        raw_o[j][i], sco[i]));
                    me[i] = _mm256_add_epi32(me[i],
                        _mm256_mullo_epi32(mne[i], bs));
                    mo[i] = _mm256_add_epi32(mo[i],
                        _mm256_mullo_epi32(mno[i], bs));
                }
            }
            const float *dp = (const float *)((const uint8_t *)L->d
                                              + idx * L->sd);
            const float *dmp = (const float *)((const uint8_t *)L->dm
                                               + idx * L->sdm);
            __m256 de[4], do_[4], dme[4], dmo[4];
            load_f32_32(dp, de); load_f32_32(dp + 32, do_);
            load_f32_32(dmp, dme); load_f32_32(dmp + 32, dmo);
            __m256 ad = _mm256_set1_ps(acts[b].d);
            for (int i = 0; i < 4; i++) {
                __m256 te = _mm256_sub_ps(
                    _mm256_mul_ps(de[i], _mm256_cvtepi32_ps(se[i])),
                    _mm256_mul_ps(dme[i], _mm256_cvtepi32_ps(me[i])));
                __m256 to = _mm256_sub_ps(
                    _mm256_mul_ps(do_[i], _mm256_cvtepi32_ps(so[i])),
                    _mm256_mul_ps(dmo[i], _mm256_cvtepi32_ps(mo[i])));
                oe[i] = _mm256_add_ps(oe[i], _mm256_mul_ps(ad, te));
                oo[i] = _mm256_add_ps(oo[i], _mm256_mul_ps(ad, to));
            }
        }
        float le[32], lo[32];
        for (int i = 0; i < 4; i++) {
            _mm256_storeu_ps(le + i * 8, oe[i]);
            _mm256_storeu_ps(lo + i * 8, oo[i]);
        }
        for (int p = 0; p < 32; p++) {
            out[rg * 64 + 2 * p] = le[p];
            out[rg * 64 + 2 * p + 1] = lo[p];
        }
    }
}

__attribute__((noinline))
static void q6_matvec2p(const Q6Lay *L, const Act *acts, float *out) {
    int groups = L->rows / 32, B = L->blocks;
    for (int rg = 0; rg < groups; rg++) {
        __m256 o[4];
        for (int i = 0; i < 4; i++) o[i] = _mm256_setzero_ps();
        for (int b = 0; b < B; b++) {
            size_t idx = (size_t)(rg * B + b);
            const int8_t *c = L->c + idx * L->sc_;
            __m256i raw[16][4];
            for (int j = 0; j < 16; j++) {
                __m256i aa[2], ab[2];
                for (int i = 0; i < 2; i++)
                    aa[i] = ab[i] = _mm256_setzero_si256();
                for (int k = 0; k < 16; k += 2) {
                    __m256i w[2];
                    widen_i8_32(c + (j * 16 + k) * 32, w);
                    __m256i q = _mm256_set1_epi16(acts[b].qs[j * 16 + k]);
                    for (int i = 0; i < 2; i++)
                        aa[i] = _mm256_add_epi16(aa[i],
                            _mm256_mullo_epi16(w[i], q));
                    widen_i8_32(c + (j * 16 + k + 1) * 32, w);
                    q = _mm256_set1_epi16(acts[b].qs[j * 16 + k + 1]);
                    for (int i = 0; i < 2; i++)
                        ab[i] = _mm256_add_epi16(ab[i],
                            _mm256_mullo_epi16(w[i], q));
                }
                __m256i a32[4], b32[4];
                widen16_32(aa, a32); widen16_32(ab, b32);
                for (int i = 0; i < 4; i++)
                    raw[j][i] = _mm256_add_epi32(a32[i], b32[i]);
            }
            const int8_t *sc = L->sc + idx * L->ssc;
            __m256i t[4];
            for (int i = 0; i < 4; i++) t[i] = _mm256_setzero_si256();
            for (int j = 0; j < 16; j++) {
                __m256i sc16[2], sc32[4];
                widen_i8_32(sc + j * 32, sc16);
                widen16_32(sc16, sc32);
                for (int i = 0; i < 4; i++)
                    t[i] = _mm256_add_epi32(t[i], _mm256_mullo_epi32(
                        raw[j][i], sc32[i]));
            }
            const float *dp = (const float *)((const uint8_t *)L->d
                                              + idx * L->sd);
            __m256 dv[4];
            load_f32_32(dp, dv);
            __m256 ad = _mm256_set1_ps(acts[b].d);
            for (int i = 0; i < 4; i++)
                o[i] = _mm256_add_ps(o[i], _mm256_mul_ps(
                    _mm256_mul_ps(ad, dv[i]), _mm256_cvtepi32_ps(t[i])));
        }
        for (int i = 0; i < 4; i++)
            _mm256_storeu_ps(out + rg * 32 + i * 8, o[i]);
    }
}

// ---------------- data build ----------------
// Canonical SoA filled with valid-range values; AA = memcpy;
// int = field copies into interleaved records.
typedef struct { Q4Lay lay; void *mem[5]; size_t bytes; } Q4Var;
typedef struct { Q6Lay lay; void *mem[3]; size_t bytes; } Q6Var;

static void q4_build(int rows, int blocks, Q4Var v[3]) {
    size_t nb = (size_t)(rows / 64) * blocks;
    size_t nu = nb * 8192, nmeta = nb * 512, nd = nb * 256;
    uint8_t *u = xalloc(nu), *sc = xalloc(nmeta), *mn = xalloc(nmeta);
    float *d = xalloc(nd), *dm = xalloc(nd);
    for (size_t i = 0; i < nu; i++) u[i] = (uint8_t)rnd();
    for (size_t i = 0; i < nmeta; i++) {
        sc[i] = (uint8_t)(rnd() % 64); mn[i] = (uint8_t)(rnd() % 64);
    }
    for (size_t i = 0; i < nb * 64; i++) {
        d[i] = 0.0001f * (1 + (rnd() % 211));
        dm[i] = 0.0001f * (rnd() % 211);
    }
    v[0].lay = (Q4Lay){u, sc, mn, d, dm, 8192, 512, 512, 256, 256,
                       rows, blocks};
    v[0].mem[0] = u; v[0].mem[1] = sc; v[0].mem[2] = mn;
    v[0].mem[3] = d; v[0].mem[4] = dm;
    v[0].bytes = nu + 2 * nmeta + 2 * nd;
    // AA copies
    uint8_t *u2 = xalloc(nu), *sc2 = xalloc(nmeta), *mn2 = xalloc(nmeta);
    float *d2 = xalloc(nd), *dm2 = xalloc(nd);
    memcpy(u2, u, nu); memcpy(sc2, sc, nmeta); memcpy(mn2, mn, nmeta);
    memcpy(d2, d, nd); memcpy(dm2, dm, nd);
    v[1].lay = (Q4Lay){u2, sc2, mn2, d2, dm2, 8192, 512, 512, 256, 256,
                       rows, blocks};
    v[1].mem[0] = u2; v[1].mem[1] = sc2; v[1].mem[2] = mn2;
    v[1].mem[3] = d2; v[1].mem[4] = dm2;
    v[1].bytes = v[0].bytes;
    // interleaved record 9728 B
    uint8_t *rec = xalloc(nb * 9728);
    for (size_t i = 0; i < nb; i++) {
        uint8_t *r = rec + i * 9728;
        memcpy(r, u + i * 8192, 8192);
        memcpy(r + 8192, sc + i * 512, 512);
        memcpy(r + 8704, mn + i * 512, 512);
        memcpy(r + 9216, (uint8_t *)d + i * 256, 256);
        memcpy(r + 9472, (uint8_t *)dm + i * 256, 256);
    }
    v[2].lay = (Q4Lay){rec, rec + 8192, rec + 8704,
                       (float *)(rec + 9216), (float *)(rec + 9472),
                       9728, 9728, 9728, 9728, 9728, rows, blocks};
    v[2].mem[0] = rec; v[2].mem[1] = v[2].mem[2] = v[2].mem[3] =
        v[2].mem[4] = NULL;
    v[2].bytes = nb * 9728;
}

static void q6_build(int rows, int blocks, Q6Var v[3]) {
    size_t nb = (size_t)(rows / 32) * blocks;
    size_t nc = nb * 8192, nsc = nb * 512, nd = nb * 128;
    int8_t *c = xalloc(nc), *sc = xalloc(nsc);
    float *d = xalloc(nd);
    for (size_t i = 0; i < nc; i++) c[i] = (int8_t)((int)(rnd() % 64) - 32);
    for (size_t i = 0; i < nsc; i++) sc[i] = (int8_t)((int)(rnd() % 255) - 127);
    for (size_t i = 0; i < nb * 32; i++) d[i] = 0.0001f * (1 + (rnd() % 211));
    v[0].lay = (Q6Lay){c, sc, d, 8192, 512, 128, rows, blocks};
    v[0].mem[0] = c; v[0].mem[1] = sc; v[0].mem[2] = d;
    v[0].bytes = nc + nsc + nd;
    int8_t *c2 = xalloc(nc), *sc2 = xalloc(nsc);
    float *d2 = xalloc(nd);
    memcpy(c2, c, nc); memcpy(sc2, sc, nsc); memcpy(d2, d, nd);
    v[1].lay = (Q6Lay){c2, sc2, d2, 8192, 512, 128, rows, blocks};
    v[1].mem[0] = c2; v[1].mem[1] = sc2; v[1].mem[2] = d2;
    v[1].bytes = v[0].bytes;
    uint8_t *rec = xalloc(nb * 8832);
    for (size_t i = 0; i < nb; i++) {
        uint8_t *r = rec + i * 8832;
        memcpy(r, c + i * 8192, 8192);
        memcpy(r + 8192, sc + i * 512, 512);
        memcpy(r + 8704, (uint8_t *)d + i * 128, 128);
    }
    v[2].lay = (Q6Lay){(int8_t *)rec, (int8_t *)(rec + 8192),
                       (float *)(rec + 8704),
                       8832, 8832, 8832, rows, blocks};
    v[2].mem[0] = rec; v[2].mem[1] = v[2].mem[2] = NULL;
    v[2].bytes = nb * 8832;
}

// scalar oracles over first `groups` groups, soa layout
static int q4_oracle(const Q4Lay *L, const Act *acts,
                     const float *out, int groups) {
    int bad = 0;
    for (int rg = 0; rg < groups; rg++)
        for (int row = 0; row < 64; row++) {
            int pair = row / 2, parity = row % 2;
            int meta = parity * 32 + pair;
            float acc = 0.0f;
            for (int b = 0; b < L->blocks; b++) {
                size_t idx = (size_t)(rg * L->blocks + b);
                const uint8_t *u = L->u + idx * L->su;
                const uint8_t *sc = L->sc + idx * L->ssc;
                const uint8_t *mn = L->mn + idx * L->smn;
                int32_t S = 0, M = 0;
                for (int j = 0; j < 8; j++) {
                    int32_t ssum = 0;
                    for (int k = 0; k < 32; k++) {
                        int pos = j * 32 + k;
                        uint8_t byte = u[pos * 32 + pair];
                        int uu = parity ? (byte >> 4) : (byte & 0x0f);
                        ssum += uu * acts[b].qs[pos];
                    }
                    S += ssum * sc[j * 64 + meta];
                    M += (int32_t)mn[j * 64 + meta] *
                         (acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1]);
                }
                const float *dp = (const float *)((const uint8_t *)L->d
                                                  + idx * L->sd);
                const float *dmp = (const float *)((const uint8_t *)L->dm
                                                   + idx * L->sdm);
                acc += acts[b].d * (dp[meta] * (float)S
                                    - dmp[meta] * (float)M);
            }
            if (memcmp(&acc, &out[rg * 64 + row], 4)) bad++;
        }
    return bad;
}
static int q6_oracle(const Q6Lay *L, const Act *acts,
                     const float *out, int groups) {
    int bad = 0;
    for (int rg = 0; rg < groups; rg++)
        for (int lane = 0; lane < 32; lane++) {
            float acc = 0.0f;
            for (int b = 0; b < L->blocks; b++) {
                size_t idx = (size_t)(rg * L->blocks + b);
                const int8_t *c = L->c + idx * L->sc_;
                const int8_t *sc = L->sc + idx * L->ssc;
                int32_t T = 0;
                for (int j = 0; j < 16; j++) {
                    int32_t ssum = 0;
                    for (int k = 0; k < 16; k++)
                        ssum += c[(j * 16 + k) * 32 + lane] *
                                acts[b].qs[j * 16 + k];
                    T += ssum * sc[j * 32 + lane];
                }
                const float *dp = (const float *)((const uint8_t *)L->d
                                                  + idx * L->sd);
                acc += (acts[b].d * dp[lane]) * (float)T;
            }
            if (memcmp(&acc, &out[rg * 32 + lane], 4)) bad++;
        }
    return bad;
}

// ---------------- bench harness ----------------
// variants: 0 soa, 1 soaAA, 2 int, 3 soa2p, 4 int2p
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median_sorted(double *v, int n) { // sorts in place
    qsort(v, n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
#define NV 7
#define ROUNDS 41
static const char *vn[NV] = {"soa", "soaAA", "int", "soa2p", "int2p",
                             "int2pB", "soaAA2p"};

static void report(const char *name, double t[NV][ROUNDS],
                   double ratio[NV][ROUNDS], double elems,
                   double bytes, int inner) {
    for (int v = 0; v < NV; v++) {
        double tmp[ROUNDS];
        memcpy(tmp, t[v], sizeof tmp);
        double med = median_sorted(tmp, ROUNDS);
        printf("%s %s median_ms=%.4f Gelem/s=%.2f GB/s_rep=%.2f\n",
               name, vn[v], med * 1e3 / inner,
               elems * inner / med / 1e9, bytes * inner / med / 1e9);
    }
    // ratio[v] = t[ref]/t[v] paired; ref=0 except int2p also vs soa2p
    for (int v = 1; v < NV; v++) {
        double tmp[ROUNDS];
        memcpy(tmp, ratio[v], sizeof tmp);
        double med = median_sorted(tmp, ROUNDS);
        printf("%s paired %s/soa median=%.4f min=%.4f max=%.4f\n",
               name, vn[v], med, tmp[0], tmp[ROUNDS - 1]);
    }
}

int main(void) {
    struct { const char *name; int rows, blocks, inner; } q4s[2] = {
        {"q4_stream_57344x1024", 57344, 4, 1},
        {"q4_resident_2048x1024", 2048, 4, 20}};
    struct { const char *name; int rows, blocks, inner; } q6s[2] = {
        {"q6_stream_32768x1024", 32768, 4, 1},
        {"q6_resident_1024x3072", 1024, 12, 8}};
    int total_bad = 0;
    for (int s = 0; s < 2; s++) {
        Q4Var v[3];
        q4_build(q4s[s].rows, q4s[s].blocks, v);
        Act *acts = make_acts(q4s[s].blocks);
        float *out[NV];
        for (int i = 0; i < NV; i++) out[i] = xalloc(q4s[s].rows * 4);
        q4_matvec(&v[0].lay, acts, out[0]);
        q4_matvec(&v[1].lay, acts, out[1]);
        q4_matvec(&v[2].lay, acts, out[2]);
        q4_matvec2p(&v[0].lay, acts, out[3]);
        q4_matvec2p(&v[2].lay, acts, out[4]);
        size_t nb4 = (size_t)(q4s[s].rows / 64) * q4s[s].blocks;
        uint8_t *recB = xalloc(nb4 * 9728);
        memcpy(recB, v[2].mem[0], nb4 * 9728);
        Q4Lay layB = {recB, recB + 8192, recB + 8704,
                      (float *)(recB + 9216), (float *)(recB + 9472),
                      9728, 9728, 9728, 9728, 9728,
                      q4s[s].rows, q4s[s].blocks};
        q4_matvec2p(&layB, acts, out[5]);
        q4_matvec2p(&v[1].lay, acts, out[6]);
        int bad = 0;
        for (int i = 1; i < NV; i++)
            bad += memcmp(out[0], out[i], q4s[s].rows * 4) != 0;
        int bad_or = q4_oracle(&v[0].lay, acts, out[0], 2);
        printf("%s bytes=%zu exact_all=%d oracle_bad=%d chk=%.6f\n",
               q4s[s].name, v[0].bytes, bad == 0, bad_or,
               out[0][0] + out[0][q4s[s].rows - 1]);
        total_bad += bad + bad_or;
        double t[NV][ROUNDS], ratio[NV][ROUNDS], ratio42[ROUNDS];
        double ratio52[ROUNDS], ratio62[ROUNDS];
        for (int r = 0; r < ROUNDS + 3; r++) {
            double tt[NV];
            for (int pi = 0; pi < NV; pi++) {
                int vi = (r % 2 == 0) ? (pi + r) % NV
                                      : (NV - 1 - ((pi + r) % NV));
                double t0 = cpu_now();
                for (int in = 0; in < q4s[s].inner; in++) {
                    if (vi < 3) q4_matvec(&v[vi].lay, acts, out[vi]);
                    else if (vi == 3) q4_matvec2p(&v[0].lay, acts, out[3]);
                    else if (vi == 4) q4_matvec2p(&v[2].lay, acts, out[4]);
                    else if (vi == 5) q4_matvec2p(&layB, acts, out[5]);
                    else q4_matvec2p(&v[1].lay, acts, out[6]);
                }
                tt[vi] = cpu_now() - t0;
            }
            if (r >= 3) {
                for (int vi = 0; vi < NV; vi++) {
                    t[vi][r - 3] = tt[vi];
                    ratio[vi][r - 3] = tt[0] / tt[vi];
                }
                ratio42[r - 3] = tt[3] / tt[4];
                ratio52[r - 3] = tt[3] / tt[5];
                ratio62[r - 3] = tt[3] / tt[6];
            }
        }
        double elems = (double)q4s[s].rows * q4s[s].blocks * 256;
        report(q4s[s].name, t, ratio, elems, (double)v[0].bytes,
               q4s[s].inner);
        double med42 = median_sorted(ratio42, ROUNDS);
        printf("%s paired int2p/soa2p median=%.4f min=%.4f max=%.4f\n",
               q4s[s].name, med42, ratio42[0], ratio42[ROUNDS - 1]);
        double med52 = median_sorted(ratio52, ROUNDS);
        printf("%s paired int2pB/soa2p median=%.4f min=%.4f max=%.4f\n",
               q4s[s].name, med52, ratio52[0], ratio52[ROUNDS - 1]);
        double med62 = median_sorted(ratio62, ROUNDS);
        printf("%s paired soaAA2p/soa2p median=%.4f min=%.4f max=%.4f\n",
               q4s[s].name, med62, ratio62[0], ratio62[ROUNDS - 1]);
        free(recB);
        for (int i = 0; i < 3; i++)
            for (int m = 0; m < 5; m++) free(v[i].mem[m]);
        for (int i = 0; i < NV; i++) free(out[i]);
        free(acts);
    }
    for (int s = 0; s < 2; s++) {
        Q6Var v[3];
        q6_build(q6s[s].rows, q6s[s].blocks, v);
        Act *acts = make_acts(q6s[s].blocks);
        float *out[NV];
        for (int i = 0; i < NV; i++) out[i] = xalloc(q6s[s].rows * 4);
        q6_matvec(&v[0].lay, acts, out[0]);
        q6_matvec(&v[1].lay, acts, out[1]);
        q6_matvec(&v[2].lay, acts, out[2]);
        q6_matvec2p(&v[0].lay, acts, out[3]);
        q6_matvec2p(&v[2].lay, acts, out[4]);
        size_t nb6 = (size_t)(q6s[s].rows / 32) * q6s[s].blocks;
        uint8_t *recB = xalloc(nb6 * 8832);
        memcpy(recB, v[2].mem[0], nb6 * 8832);
        Q6Lay layB = {(int8_t *)recB, (int8_t *)(recB + 8192),
                      (float *)(recB + 8704), 8832, 8832, 8832,
                      q6s[s].rows, q6s[s].blocks};
        q6_matvec2p(&layB, acts, out[5]);
        q6_matvec2p(&v[1].lay, acts, out[6]);
        int bad = 0;
        for (int i = 1; i < NV; i++)
            bad += memcmp(out[0], out[i], q6s[s].rows * 4) != 0;
        int bad_or = q6_oracle(&v[0].lay, acts, out[0], 2);
        printf("%s bytes=%zu exact_all=%d oracle_bad=%d chk=%.6f\n",
               q6s[s].name, v[0].bytes, bad == 0, bad_or,
               out[0][0] + out[0][q6s[s].rows - 1]);
        total_bad += bad + bad_or;
        double t[NV][ROUNDS], ratio[NV][ROUNDS], ratio42[ROUNDS];
        double ratio52[ROUNDS], ratio62[ROUNDS];
        for (int r = 0; r < ROUNDS + 3; r++) {
            double tt[NV];
            for (int pi = 0; pi < NV; pi++) {
                int vi = (r % 2 == 0) ? (pi + r) % NV
                                      : (NV - 1 - ((pi + r) % NV));
                double t0 = cpu_now();
                for (int in = 0; in < q6s[s].inner; in++) {
                    if (vi < 3) q6_matvec(&v[vi].lay, acts, out[vi]);
                    else if (vi == 3) q6_matvec2p(&v[0].lay, acts, out[3]);
                    else if (vi == 4) q6_matvec2p(&v[2].lay, acts, out[4]);
                    else if (vi == 5) q6_matvec2p(&layB, acts, out[5]);
                    else q6_matvec2p(&v[1].lay, acts, out[6]);
                }
                tt[vi] = cpu_now() - t0;
            }
            if (r >= 3) {
                for (int vi = 0; vi < NV; vi++) {
                    t[vi][r - 3] = tt[vi];
                    ratio[vi][r - 3] = tt[0] / tt[vi];
                }
                ratio42[r - 3] = tt[3] / tt[4];
                ratio52[r - 3] = tt[3] / tt[5];
                ratio62[r - 3] = tt[3] / tt[6];
            }
        }
        double elems = (double)q6s[s].rows * q6s[s].blocks * 256;
        report(q6s[s].name, t, ratio, elems, (double)v[0].bytes,
               q6s[s].inner);
        double med42 = median_sorted(ratio42, ROUNDS);
        printf("%s paired int2p/soa2p median=%.4f min=%.4f max=%.4f\n",
               q6s[s].name, med42, ratio42[0], ratio42[ROUNDS - 1]);
        double med52 = median_sorted(ratio52, ROUNDS);
        printf("%s paired int2pB/soa2p median=%.4f min=%.4f max=%.4f\n",
               q6s[s].name, med52, ratio52[0], ratio52[ROUNDS - 1]);
        double med62 = median_sorted(ratio62, ROUNDS);
        printf("%s paired soaAA2p/soa2p median=%.4f min=%.4f max=%.4f\n",
               q6s[s].name, med62, ratio62[0], ratio62[ROUNDS - 1]);
        free(recB);
        for (int i = 0; i < 3; i++)
            for (int m = 0; m < 3; m++) free(v[i].mem[m]);
        for (int i = 0; i < NV; i++) free(out[i]);
        free(acts);
    }
    printf("TOTAL_BAD=%d\n", total_bad);
    return total_bad != 0;
}
