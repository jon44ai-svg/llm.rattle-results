// s486 cache-blocking matvec probe, exact [VM t1]: shipped
// rg-outer/b-inner loop order vs rg-panel (rgpG: panel of G
// row-groups, b middle, rg inner) and kout (b outer) on the
// shipped SoA repack layouts (Q4 r64-nib, Q6 r32-i8), AVX2
// op shape of the shipped kernels. Per-row b order and
// arithmetic identical in every variant; only interleaving
// across rows + accumulator residency change, so output
// must be bit-identical. Block-kernel arithmetic mirrors
// perf-repack-s483/repack.c. See README hypotheses.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x486486486486486ULL;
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
static inline void store_f32_32(float *p, const __m256 o[4]) {
    for (int i = 0; i < 4; i++) _mm256_storeu_ps(p + i * 8, o[i]);
}

// ---------------- Q4 r64-nib, SoA ----------------
typedef struct {
    const uint8_t *u, *sc, *mn; const float *d, *dm;
    int rows, blocks;
} Q4Lay;

// One (rg,b) block: oe/oo are even/odd row accumulators.
static inline void q4_block(const Q4Lay *L, size_t idx,
                            const Act *act,
                            __m256 oe[4], __m256 oo[4]) {
    const __m256i mask15 = _mm256_set1_epi16(0x0f);
    const uint8_t *u = L->u + idx * 8192;
    const uint8_t *sc = L->sc + idx * 512;
    const uint8_t *mn = L->mn + idx * 512;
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
                __m256i q = _mm256_set1_epi16(act->qs[pos]);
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
            act->bsums[2 * j] + act->bsums[2 * j + 1]);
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
    const float *dp = L->d + idx * 64;
    const float *dmp = L->dm + idx * 64;
    __m256 de[4], do_[4], dme[4], dmo[4];
    load_f32_32(dp, de); load_f32_32(dp + 32, do_);
    load_f32_32(dmp, dme); load_f32_32(dmp + 32, dmo);
    __m256 ad = _mm256_set1_ps(act->d);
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

static void q4_scatter(const float *acc64, int rg, float *out) {
    // acc64 = [even 32 | odd 32]
    for (int p = 0; p < 32; p++) {
        out[rg * 64 + 2 * p] = acc64[p];
        out[rg * 64 + 2 * p + 1] = acc64[32 + p];
    }
}

// mode: 0 base (rg,b), G>0 rgpG, -1 kout (b,rg).
// scratch: G*64 floats (rgp) or groups*64 (kout); NULL base.
__attribute__((noinline))
static void q4_matvec(const Q4Lay *L, const Act *acts, float *out,
                      int mode, float *scratch) {
    int groups = L->rows / 64, B = L->blocks;
    if (mode == 0) {
        for (int rg = 0; rg < groups; rg++) {
            __m256 oe[4], oo[4];
            for (int i = 0; i < 4; i++)
                oe[i] = oo[i] = _mm256_setzero_ps();
            for (int b = 0; b < B; b++)
                q4_block(L, (size_t)(rg * B + b), &acts[b], oe, oo);
            float acc[64];
            store_f32_32(acc, oe); store_f32_32(acc + 32, oo);
            q4_scatter(acc, rg, out);
        }
    } else if (mode > 0) {
        int G = mode;
        for (int base = 0; base < groups; base += G) {
            int gn = groups - base < G ? groups - base : G;
            memset(scratch, 0, (size_t)gn * 64 * sizeof(float));
            for (int b = 0; b < B; b++)
                for (int s = 0; s < gn; s++) {
                    int rg = base + s;
                    __m256 oe[4], oo[4];
                    load_f32_32(scratch + s * 64, oe);
                    load_f32_32(scratch + s * 64 + 32, oo);
                    q4_block(L, (size_t)(rg * B + b), &acts[b],
                             oe, oo);
                    store_f32_32(scratch + s * 64, oe);
                    store_f32_32(scratch + s * 64 + 32, oo);
                }
            for (int s = 0; s < gn; s++)
                q4_scatter(scratch + s * 64, base + s, out);
        }
    } else {
        memset(scratch, 0, (size_t)groups * 64 * sizeof(float));
        for (int b = 0; b < B; b++)
            for (int rg = 0; rg < groups; rg++) {
                __m256 oe[4], oo[4];
                load_f32_32(scratch + rg * 64, oe);
                load_f32_32(scratch + rg * 64 + 32, oo);
                q4_block(L, (size_t)(rg * B + b), &acts[b], oe, oo);
                store_f32_32(scratch + rg * 64, oe);
                store_f32_32(scratch + rg * 64 + 32, oo);
            }
        for (int rg = 0; rg < groups; rg++)
            q4_scatter(scratch + rg * 64, rg, out);
    }
}

// ---------------- Q6 r32-i8, SoA ----------------
typedef struct {
    const int8_t *c, *sc; const float *d;
    int rows, blocks;
} Q6Lay;

static inline void q6_block(const Q6Lay *L, size_t idx,
                            const Act *act, __m256 o[4]) {
    const int8_t *c = L->c + idx * 8192;
    const int8_t *sc = L->sc + idx * 512;
    __m256i t[4];
    for (int i = 0; i < 4; i++) t[i] = _mm256_setzero_si256();
    for (int j = 0; j < 16; j++) {
        __m256i aa[2], ab[2];
        for (int i = 0; i < 2; i++)
            aa[i] = ab[i] = _mm256_setzero_si256();
        for (int k = 0; k < 16; k += 2) {
            __m256i w[2];
            widen_i8_32(c + (j * 16 + k) * 32, w);
            __m256i q = _mm256_set1_epi16(act->qs[j * 16 + k]);
            for (int i = 0; i < 2; i++)
                aa[i] = _mm256_add_epi16(aa[i],
                    _mm256_mullo_epi16(w[i], q));
            widen_i8_32(c + (j * 16 + k + 1) * 32, w);
            q = _mm256_set1_epi16(act->qs[j * 16 + k + 1]);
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
    const float *dp = L->d + idx * 32;
    __m256 dv[4];
    load_f32_32(dp, dv);
    __m256 ad = _mm256_set1_ps(act->d);
    for (int i = 0; i < 4; i++)
        o[i] = _mm256_add_ps(o[i], _mm256_mul_ps(
            _mm256_mul_ps(ad, dv[i]), _mm256_cvtepi32_ps(t[i])));
}

__attribute__((noinline))
static void q6_matvec(const Q6Lay *L, const Act *acts, float *out,
                      int mode, float *scratch) {
    int groups = L->rows / 32, B = L->blocks;
    if (mode == 0) {
        for (int rg = 0; rg < groups; rg++) {
            __m256 o[4];
            for (int i = 0; i < 4; i++) o[i] = _mm256_setzero_ps();
            for (int b = 0; b < B; b++)
                q6_block(L, (size_t)(rg * B + b), &acts[b], o);
            store_f32_32(out + rg * 32, o);
        }
    } else if (mode > 0) {
        int G = mode;
        for (int base = 0; base < groups; base += G) {
            int gn = groups - base < G ? groups - base : G;
            memset(scratch, 0, (size_t)gn * 32 * sizeof(float));
            for (int b = 0; b < B; b++)
                for (int s = 0; s < gn; s++) {
                    __m256 o[4];
                    load_f32_32(scratch + s * 32, o);
                    q6_block(L, (size_t)((base + s) * B + b),
                             &acts[b], o);
                    store_f32_32(scratch + s * 32, o);
                }
            memcpy(out + base * 32, scratch,
                   (size_t)gn * 32 * sizeof(float));
        }
    } else {
        memset(scratch, 0, (size_t)groups * 32 * sizeof(float));
        for (int b = 0; b < B; b++)
            for (int rg = 0; rg < groups; rg++) {
                __m256 o[4];
                load_f32_32(scratch + rg * 32, o);
                q6_block(L, (size_t)(rg * B + b), &acts[b], o);
                store_f32_32(scratch + rg * 32, o);
            }
        memcpy(out, scratch, (size_t)groups * 32 * sizeof(float));
    }
}

// ---------------- data build (base + AA copy) ----------------
typedef struct { Q4Lay lay[2]; void *mem[2][5]; size_t bytes; } Q4Data;
typedef struct { Q6Lay lay[2]; void *mem[2][3]; size_t bytes; } Q6Data;

static void q4_build(int rows, int blocks, Q4Data *D) {
    size_t nb = (size_t)(rows / 64) * blocks;
    size_t nu = nb * 8192, nmeta = nb * 512, nd = nb * 256;
    for (int v = 0; v < 2; v++) {
        uint8_t *u = xalloc(nu), *sc = xalloc(nmeta), *mn = xalloc(nmeta);
        float *d = xalloc(nd), *dm = xalloc(nd);
        if (v == 0) {
            for (size_t i = 0; i < nu; i++) u[i] = (uint8_t)rnd();
            for (size_t i = 0; i < nmeta; i++) {
                sc[i] = (uint8_t)(rnd() % 64);
                mn[i] = (uint8_t)(rnd() % 64);
            }
            for (size_t i = 0; i < nb * 64; i++) {
                d[i] = 0.0001f * (1 + (rnd() % 211));
                dm[i] = 0.0001f * (rnd() % 211);
            }
        } else {
            memcpy(u, D->lay[0].u, nu); memcpy(sc, D->lay[0].sc, nmeta);
            memcpy(mn, D->lay[0].mn, nmeta);
            memcpy(d, D->lay[0].d, nd); memcpy(dm, D->lay[0].dm, nd);
        }
        D->lay[v] = (Q4Lay){u, sc, mn, d, dm, rows, blocks};
        D->mem[v][0] = u; D->mem[v][1] = sc; D->mem[v][2] = mn;
        D->mem[v][3] = d; D->mem[v][4] = dm;
    }
    D->bytes = nu + 2 * nmeta + 2 * nd;
}
static void q4_free(Q4Data *D) {
    for (int v = 0; v < 2; v++)
        for (int m = 0; m < 5; m++) free(D->mem[v][m]);
}
static void q6_build(int rows, int blocks, Q6Data *D) {
    size_t nb = (size_t)(rows / 32) * blocks;
    size_t nc = nb * 8192, nsc = nb * 512, nd = nb * 128;
    for (int v = 0; v < 2; v++) {
        int8_t *c = xalloc(nc), *sc = xalloc(nsc);
        float *d = xalloc(nd);
        if (v == 0) {
            for (size_t i = 0; i < nc; i++)
                c[i] = (int8_t)((int)(rnd() % 64) - 32);
            for (size_t i = 0; i < nsc; i++)
                sc[i] = (int8_t)((int)(rnd() % 255) - 127);
            for (size_t i = 0; i < nb * 32; i++)
                d[i] = 0.0001f * (1 + (rnd() % 211));
        } else {
            memcpy(c, D->lay[0].c, nc); memcpy(sc, D->lay[0].sc, nsc);
            memcpy(d, D->lay[0].d, nd);
        }
        D->lay[v] = (Q6Lay){c, sc, d, rows, blocks};
        D->mem[v][0] = c; D->mem[v][1] = sc; D->mem[v][2] = d;
    }
    D->bytes = nc + nsc + nd;
}
static void q6_free(Q6Data *D) {
    for (int v = 0; v < 2; v++)
        for (int m = 0; m < 3; m++) free(D->mem[v][m]);
}

// scalar oracles over first `groups` groups (as s483)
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
                const uint8_t *u = L->u + idx * 8192;
                const uint8_t *sc = L->sc + idx * 512;
                const uint8_t *mn = L->mn + idx * 512;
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
                acc += acts[b].d * (L->d[idx * 64 + meta] * (float)S
                                    - L->dm[idx * 64 + meta] * (float)M);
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
                const int8_t *c = L->c + idx * 8192;
                const int8_t *sc = L->sc + idx * 512;
                int32_t T = 0;
                for (int j = 0; j < 16; j++) {
                    int32_t ssum = 0;
                    for (int k = 0; k < 16; k++)
                        ssum += c[(j * 16 + k) * 32 + lane] *
                                acts[b].qs[j * 16 + k];
                    T += ssum * sc[j * 32 + lane];
                }
                acc += (acts[b].d * L->d[idx * 32 + lane]) * (float)T;
            }
            if (memcmp(&acc, &out[rg * 32 + lane], 4)) bad++;
        }
    return bad;
}

// ---------------- bench harness ----------------
#define NV 7
#define ROUNDS 31
static const char *vn[NV] = {"base", "baseAA", "rgp2", "rgp4",
                             "rgp8", "rgp16", "kout"};
static const int vmode[NV] = {0, 0, 2, 4, 8, 16, -1};

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median_sorted(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static void report(const char *name, double t[NV][ROUNDS],
                   double elems, double bytes, int inner) {
    for (int v = 0; v < NV; v++) {
        double tmp[ROUNDS];
        memcpy(tmp, t[v], sizeof tmp);
        double med = median_sorted(tmp, ROUNDS);
        printf("%s %s median_ms=%.4f Gelem/s=%.2f GB/s_rep=%.2f\n",
               name, vn[v], med * 1e3 / inner,
               elems * inner / med / 1e9, bytes * inner / med / 1e9);
    }
    for (int v = 1; v < NV; v++) {
        double ratio[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) ratio[r] = t[0][r] / t[v][r];
        double med = median_sorted(ratio, ROUNDS);
        printf("%s paired %s/base median=%.4f min=%.4f max=%.4f\n",
               name, vn[v], med, ratio[0], ratio[ROUNDS - 1]);
    }
}

static int run_q4(const char *name, int rows, int blocks, int inner,
                  int timed) {
    Q4Data D;
    q4_build(rows, blocks, &D);
    Act *acts = make_acts(blocks);
    int groups = rows / 64;
    float *out[NV];
    for (int i = 0; i < NV; i++) out[i] = xalloc(rows * 4);
    float *scratch = xalloc((size_t)groups * 64 * sizeof(float));
    for (int v = 0; v < NV; v++)
        q4_matvec(&D.lay[v == 1], acts, out[v], vmode[v], scratch);
    int bad = 0;
    for (int i = 1; i < NV; i++)
        bad += memcmp(out[0], out[i], rows * 4) != 0;
    int bad_or = q4_oracle(&D.lay[0], acts, out[0],
                           groups < 2 ? groups : 2);
    printf("%s bytes=%zu exact_all=%d oracle_bad=%d chk=%.6f\n",
           name, D.bytes, bad == 0, bad_or,
           out[0][0] + out[0][rows - 1]);
    if (bad || bad_or) {
        printf("EXACTNESS FAIL %s, aborting before timing\n", name);
        return bad + bad_or;
    }
    if (timed) {
        double t[NV][ROUNDS];
        for (int r = 0; r < ROUNDS + 3; r++) {
            double tt[NV];
            for (int pi = 0; pi < NV; pi++) {
                int vi = (r % 2 == 0) ? (pi + r) % NV
                                      : (NV - 1 - ((pi + r) % NV));
                double t0 = cpu_now();
                for (int in = 0; in < inner; in++)
                    q4_matvec(&D.lay[vi == 1], acts, out[vi],
                              vmode[vi], scratch);
                tt[vi] = cpu_now() - t0;
            }
            if (r >= 3)
                for (int vi = 0; vi < NV; vi++) t[vi][r - 3] = tt[vi];
        }
        // exactness re-check after timing (scratch reuse safety)
        int bad2 = 0;
        for (int i = 1; i < NV; i++)
            bad2 += memcmp(out[0], out[i], rows * 4) != 0;
        printf("%s exact_after_timing=%d\n", name, bad2 == 0);
        report(name, t, (double)rows * blocks * 256,
               (double)D.bytes, inner);
        bad += bad2;
    }
    for (int i = 0; i < NV; i++) free(out[i]);
    free(scratch); free(acts); q4_free(&D);
    return bad;
}

static int run_q6(const char *name, int rows, int blocks, int inner,
                  int timed) {
    Q6Data D;
    q6_build(rows, blocks, &D);
    Act *acts = make_acts(blocks);
    int groups = rows / 32;
    float *out[NV];
    for (int i = 0; i < NV; i++) out[i] = xalloc(rows * 4);
    float *scratch = xalloc((size_t)groups * 32 * sizeof(float));
    for (int v = 0; v < NV; v++)
        q6_matvec(&D.lay[v == 1], acts, out[v], vmode[v], scratch);
    int bad = 0;
    for (int i = 1; i < NV; i++)
        bad += memcmp(out[0], out[i], rows * 4) != 0;
    int bad_or = q6_oracle(&D.lay[0], acts, out[0],
                           groups < 2 ? groups : 2);
    printf("%s bytes=%zu exact_all=%d oracle_bad=%d chk=%.6f\n",
           name, D.bytes, bad == 0, bad_or,
           out[0][0] + out[0][rows - 1]);
    if (bad || bad_or) {
        printf("EXACTNESS FAIL %s, aborting before timing\n", name);
        return bad + bad_or;
    }
    if (timed) {
        double t[NV][ROUNDS];
        for (int r = 0; r < ROUNDS + 3; r++) {
            double tt[NV];
            for (int pi = 0; pi < NV; pi++) {
                int vi = (r % 2 == 0) ? (pi + r) % NV
                                      : (NV - 1 - ((pi + r) % NV));
                double t0 = cpu_now();
                for (int in = 0; in < inner; in++)
                    q6_matvec(&D.lay[vi == 1], acts, out[vi],
                              vmode[vi], scratch);
                tt[vi] = cpu_now() - t0;
            }
            if (r >= 3)
                for (int vi = 0; vi < NV; vi++) t[vi][r - 3] = tt[vi];
        }
        int bad2 = 0;
        for (int i = 1; i < NV; i++)
            bad2 += memcmp(out[0], out[i], rows * 4) != 0;
        printf("%s exact_after_timing=%d\n", name, bad2 == 0);
        report(name, t, (double)rows * blocks * 256,
               (double)D.bytes, inner);
        bad += bad2;
    }
    for (int i = 0; i < NV; i++) free(out[i]);
    free(scratch); free(acts); q6_free(&D);
    return bad;
}

int main(void) {
    int total_bad = 0;
    // exactness-only tail shapes first (panel tails, nb=1/2)
    total_bad += run_q4("q4_tail_192x512", 192, 2, 1, 0);
    total_bad += run_q4("q4_tail_128x256", 128, 1, 1, 0);
    total_bad += run_q6("q6_tail_96x512", 96, 2, 1, 0);
    if (total_bad) {
        printf("TOTAL_BAD=%d\n", total_bad);
        return 1;
    }
    total_bad += run_q4("q4_stream_57344x1024", 57344, 4, 1, 1);
    total_bad += run_q4("q4_down_1024x3072", 1024, 12, 20, 1);
    total_bad += run_q6("q6_stream_32768x1024", 32768, 4, 1, 1);
    total_bad += run_q6("q6_down_1024x3072", 1024, 12, 10, 1);
    printf("TOTAL_BAD=%d\n", total_bad);
    return total_bad != 0;
}
