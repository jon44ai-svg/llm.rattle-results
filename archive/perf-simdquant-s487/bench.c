// s487: SIMD quantize variants, exact vs scalar oracle (s120 semantics).
// AVX2 only, no VNNI/AVX-512. See README.md hypotheses (written first).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;
_Static_assert(sizeof(Q8K) == 292, "layout");

static int32_t nearest_int(float f) {
    float v = f + 12582912.0f;
    uint32_t b; memcpy(&b, &v, 4);
    return (int32_t)(b & 0x007fffff) - 0x00400000;
}

// Scalar oracle, plain C (autovectorization allowed, s120 convention).
static int quant_scalar(const float *x, Q8K *out, int blocks) {
    for (int blk = 0; blk < blocks; blk++, x += 256, out++) {
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float ax = x[j] < 0.0f ? -x[j] : x[j];
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0.0f) { memset(out, 0, sizeof *out); continue; }
        float iscale = -127.0f / max;
        for (int j = 0; j < 256; j++) {
            int32_t v = nearest_int(iscale * x[j]);
            out->qs[j] = (int8_t)(v > 127 ? 127 : v);
        }
        for (int b = 0; b < 16; b++) {
            int32_t s = 0;
            for (int i = 0; i < 16; i++) s += out->qs[b * 16 + i];
            out->bsums[b] = (int16_t)s;
        }
        out->d = 1.0f / iscale;
    }
    return 0;
}

// Shipped-form scalar finite guard (s208), kept scalar like Rattle.
__attribute__((optimize("no-tree-vectorize,no-tree-slp-vectorize"), noinline))
static int guard_scan_scalar(const float *x) {
    for (int j = 0; j < 256; j++) if (x[j] * 0.0f != 0.0f) return 1;
    return 0;
}


// Rare-path NaN scan for guard_qs amax==0 blocks; noinline so it
// does not bloat/unroll into the hot quantize loop.
__attribute__((target("avx2"), noinline))
static int guard_scan_unord(const float *x) {
    __m256 u = _mm256_setzero_ps();
    for (int j = 0; j < 256; j += 8) {
        __m256 v = _mm256_loadu_ps(x + j);
        u = _mm256_or_ps(u, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
    }
    return _mm256_movemask_ps(u) != 0;
}

// ROUND: 0 magic, 1 cvtps. BSUMS: 0 madd-sep, 1 sad-sep, 2 sad-fused,
// 3 none. PACK: 0 packs128, 1 packs256+unpack/blend fixup.
// GUARD: 0 none, 1 scalar pre-scan, 2 simd cmpunord fused into amax,
// 3 guard_qs: qs==-128 sentinel (NaN) + amax finite (inf) + zero-path scan.
__attribute__((target("avx2"), always_inline))
static inline int quant_core(const float *x, Q8K *out, int blocks,
                             const int ROUND, const int BSUMS,
                             const int PACK, const int GUARD) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff);
    const __m256i bias = _mm256_set1_epi32(0x00400000);
    const __m256i clamp = _mm256_set1_epi32(127);
    const __m256i bias8 = _mm256_set1_epi8((char)0x80);
    int bad = 0;
    for (int blk = 0; blk < blocks; blk++, x += 256, out++) {
        if (GUARD == 1) bad += guard_scan_scalar(x);
        __m256 vm = _mm256_setzero_ps();
        __m256 unord = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            __m256 v0 = _mm256_loadu_ps(x + j);
            __m256 v1 = _mm256_loadu_ps(x + j + 8);
            __m256 v2 = _mm256_loadu_ps(x + j + 16);
            __m256 v3 = _mm256_loadu_ps(x + j + 24);
            if (GUARD == 2) {
                unord = _mm256_or_ps(unord, _mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
                unord = _mm256_or_ps(unord, _mm256_cmp_ps(v1, v1, _CMP_UNORD_Q));
                unord = _mm256_or_ps(unord, _mm256_cmp_ps(v2, v2, _CMP_UNORD_Q));
                unord = _mm256_or_ps(unord, _mm256_cmp_ps(v3, v3, _CMP_UNORD_Q));
            }
            __m256 a0 = _mm256_and_ps(v0, absmask);
            __m256 a1 = _mm256_and_ps(v1, absmask);
            __m256 a2 = _mm256_and_ps(v2, absmask);
            __m256 a3 = _mm256_and_ps(v3, absmask);
            vm = _mm256_max_ps(vm, _mm256_max_ps(_mm256_max_ps(a0, a1),
                                                 _mm256_max_ps(a2, a3)));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vm),
                                 _mm256_extractf128_ps(vm, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4e));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xb1));
        float amax = _mm_cvtss_f32(m128);
        if (GUARD == 2 &&
            (_mm256_movemask_ps(unord) != 0 || !isfinite(amax))) bad++;
        if (GUARD == 3 && !isfinite(amax)) bad++;
        if (amax == 0.0f) {
            if (GUARD == 3 && guard_scan_unord(x)) bad++;
            out->d = 0.0f; memset(out->qs, 0, 256);
            if (BSUMS != 3) memset(out->bsums, 0, 32);
            continue;
        }
        float max = 0.0f; // first index with |x|==amax (tie rule)
        for (int j = 0; j < 256; j++) {
            float ax = x[j] < 0.0f ? -x[j] : x[j];
            if (ax == amax) { max = x[j]; break; }
        }
        float iscale = -127.0f / max;
        __m256 vis = _mm256_set1_ps(iscale);
        __m256i neg128acc = _mm256_setzero_si256();
        const __m256i neg128 = _mm256_set1_epi8((char)-128);
        for (int j = 0; j < 256; j += 32) {
            __m256i v[4];
            for (int k = 0; k < 4; k++) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * k));
                __m256i iv;
                if (ROUND == 0) {
                    __m256 f = _mm256_add_ps(p, magic);
                    iv = _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_castps_si256(f), mant), bias);
                } else {
                    iv = _mm256_cvtps_epi32(p);
                }
                v[k] = _mm256_min_epi32(iv, clamp);
            }
            __m256i q32;
            if (PACK == 0) {
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(v[0]),
                                             _mm256_extracti128_si256(v[0], 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(v[1]),
                                             _mm256_extracti128_si256(v[1], 1));
                __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(v[2]),
                                             _mm256_extracti128_si256(v[2], 1));
                __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(v[3]),
                                             _mm256_extracti128_si256(v[3], 1));
                q32 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_packs_epi16(p0, p1)),
                    _mm_packs_epi16(p2, p3), 1);
            } else {
                __m256i p01 = _mm256_packs_epi32(v[0], v[1]);
                __m256i p23 = _mm256_packs_epi32(v[2], v[3]);
                __m256i q = _mm256_packs_epi16(p01, p23);
                __m256i sw = _mm256_permute4x64_epi64(q, 0x4e);
                // unpacklo low lane = elems 0..15, unpackhi low lane
                // = elems 16..31 (each as 4-byte groups interleaved
                // from q's two lanes); splice the two low lanes.
                q32 = _mm256_inserti128_si256(
                    _mm256_unpacklo_epi32(q, sw),
                    _mm256_castsi256_si128(_mm256_unpackhi_epi32(q, sw)), 1);
            }
            _mm256_storeu_si256((__m256i *)(out->qs + j), q32);
            if (GUARD == 3)
                neg128acc = _mm256_or_si256(neg128acc,
                                            _mm256_cmpeq_epi8(q32, neg128));
            if (BSUMS == 2) {
                __m256i sad = _mm256_sad_epu8(
                    _mm256_xor_si256(q32, bias8), _mm256_setzero_si256());
                __m256i t = _mm256_add_epi16(sad, _mm256_srli_si256(sad, 8));
                out->bsums[j / 16] =
                    (int16_t)(_mm256_extract_epi16(t, 0) - 2048);
                out->bsums[j / 16 + 1] =
                    (int16_t)(_mm256_extract_epi16(t, 8) - 2048);
            }
        }
        out->d = 1.0f / iscale;
        if (GUARD == 3 && _mm256_movemask_epi8(neg128acc) != 0) bad++;
        if (BSUMS == 0) { // madd separate pass (s120 form)
            const __m256i ones = _mm256_set1_epi16(1);
            for (int b = 0; b < 16; b++) {
                __m128i q = _mm_loadu_si128((const __m128i *)(out->qs + b * 16));
                __m256i w = _mm256_cvtepi8_epi16(q);
                __m256i pairs = _mm256_madd_epi16(w, ones);
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(pairs),
                                          _mm256_extracti128_si256(pairs, 1));
                s = _mm_hadd_epi32(s, s);
                s = _mm_hadd_epi32(s, s);
                out->bsums[b] = (int16_t)_mm_cvtsi128_si32(s);
            }
        } else if (BSUMS == 1) { // sad separate pass
            for (int j = 0; j < 256; j += 32) {
                __m256i q32 = _mm256_loadu_si256((const __m256i *)(out->qs + j));
                __m256i sad = _mm256_sad_epu8(
                    _mm256_xor_si256(q32, bias8), _mm256_setzero_si256());
                __m256i t = _mm256_add_epi16(sad, _mm256_srli_si256(sad, 8));
                out->bsums[j / 16] =
                    (int16_t)(_mm256_extract_epi16(t, 0) - 2048);
                out->bsums[j / 16 + 1] =
                    (int16_t)(_mm256_extract_epi16(t, 8) - 2048);
            }
        }
    }
    return bad;
}

// Two blocks interleaved, cvt + sad-fused + packs128 (H6).
__attribute__((target("avx2")))
static int quant_x2(const float *x, Q8K *out, int blocks) {
    int blk = 0;
    for (; blk + 1 < blocks; blk += 2) {
        const float *xa = x + blk * 256, *xb = xa + 256;
        Q8K *oa = out + blk, *ob = oa + 1;
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(xa + j), absmask);
            __m256 b0 = _mm256_and_ps(_mm256_loadu_ps(xb + j), absmask);
            __m256 a1 = _mm256_and_ps(_mm256_loadu_ps(xa + j + 8), absmask);
            __m256 b1 = _mm256_and_ps(_mm256_loadu_ps(xb + j + 8), absmask);
            __m256 a2 = _mm256_and_ps(_mm256_loadu_ps(xa + j + 16), absmask);
            __m256 b2 = _mm256_and_ps(_mm256_loadu_ps(xb + j + 16), absmask);
            __m256 a3 = _mm256_and_ps(_mm256_loadu_ps(xa + j + 24), absmask);
            __m256 b3 = _mm256_and_ps(_mm256_loadu_ps(xb + j + 24), absmask);
            va = _mm256_max_ps(va, _mm256_max_ps(_mm256_max_ps(a0, a1),
                                                 _mm256_max_ps(a2, a3)));
            vb = _mm256_max_ps(vb, _mm256_max_ps(_mm256_max_ps(b0, b1),
                                                 _mm256_max_ps(b2, b3)));
        }
        float amax[2];
        __m256 vv[2] = {va, vb};
        for (int s = 0; s < 2; s++) {
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(vv[s]),
                                  _mm256_extractf128_ps(vv[s], 1));
            m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x4e));
            m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0xb1));
            amax[s] = _mm_cvtss_f32(m);
        }
        if (amax[0] == 0.0f || amax[1] == 0.0f) { // rare: single path
            quant_core(xa, oa, 1, 1, 2, 0, 0);
            quant_core(xb, ob, 1, 1, 2, 0, 0);
            continue;
        }
        const float *xs[2] = {xa, xb};
        Q8K *os[2] = {oa, ob};
        __m256 vis[2];
        for (int s = 0; s < 2; s++) {
            float max = 0.0f;
            for (int j = 0; j < 256; j++) {
                float ax = xs[s][j] < 0.0f ? -xs[s][j] : xs[s][j];
                if (ax == amax[s]) { max = xs[s][j]; break; }
            }
            float iscale = -127.0f / max;
            vis[s] = _mm256_set1_ps(iscale);
            os[s]->d = 1.0f / iscale;
        }
        const __m256i clamp = _mm256_set1_epi32(127);
        const __m256i bias8 = _mm256_set1_epi8((char)0x80);
        for (int j = 0; j < 256; j += 32) {
            for (int s = 0; s < 2; s++) {
                __m256i v[4];
                for (int k = 0; k < 4; k++)
                    v[k] = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(
                        vis[s], _mm256_loadu_ps(xs[s] + j + 8 * k))), clamp);
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(v[0]),
                                             _mm256_extracti128_si256(v[0], 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(v[1]),
                                             _mm256_extracti128_si256(v[1], 1));
                __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(v[2]),
                                             _mm256_extracti128_si256(v[2], 1));
                __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(v[3]),
                                             _mm256_extracti128_si256(v[3], 1));
                __m256i q32 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_packs_epi16(p0, p1)),
                    _mm_packs_epi16(p2, p3), 1);
                _mm256_storeu_si256((__m256i *)(os[s]->qs + j), q32);
                __m256i sad = _mm256_sad_epu8(
                    _mm256_xor_si256(q32, bias8), _mm256_setzero_si256());
                __m256i t = _mm256_add_epi16(sad, _mm256_srli_si256(sad, 8));
                os[s]->bsums[j / 16] =
                    (int16_t)(_mm256_extract_epi16(t, 0) - 2048);
                os[s]->bsums[j / 16 + 1] =
                    (int16_t)(_mm256_extract_epi16(t, 8) - 2048);
            }
        }
    }
    if (blk < blocks) quant_core(x + blk * 256, out + blk, 1, 1, 2, 0, 0);
    return 0;
}

typedef int (*QuantFn)(const float *, Q8K *, int);
#define DEFVAR(name, R, B, P, G)                                              \
    __attribute__((target("avx2")))                                           \
    static int name(const float *x, Q8K *o, int n) {                         \
        return quant_core(x, o, n, R, B, P, G);                              \
    }
DEFVAR(v_base,          0, 0, 0, 0)
DEFVAR(v_baseAA,        0, 0, 0, 0)
DEFVAR(v_cvt,           1, 0, 0, 0)
DEFVAR(v_cvt_sad,       1, 1, 0, 0)
DEFVAR(v_cvt_sad_fused, 1, 2, 0, 0)
DEFVAR(v_cvt_pack256,   1, 2, 1, 0)
DEFVAR(v_cvt_nobsums,   1, 3, 0, 0)
DEFVAR(v_guard_scalar,  1, 2, 0, 1)
DEFVAR(v_guard_simd,    1, 2, 0, 2)
DEFVAR(v_guard_qs,      1, 2, 0, 3)

static struct { const char *name; QuantFn fn; int nobsums; } VARIANTS[] = {
    {"scalar", quant_scalar, 0},   {"base", v_base, 0},
    {"baseAA", v_baseAA, 0},       {"cvt", v_cvt, 0},
    {"cvt_sad", v_cvt_sad, 0},     {"cvt_sad_fused", v_cvt_sad_fused, 0},
    {"cvt_pack256", v_cvt_pack256, 0}, {"cvt_nobsums", v_cvt_nobsums, 1},
    {"cvt_sad_x2", quant_x2, 0},   {"guard_scalar", v_guard_scalar, 0},
    {"guard_simd", v_guard_simd, 0}, {"guard_qs", v_guard_qs, 0},
};
#define NV ((int)(sizeof VARIANTS / sizeof VARIANTS[0]))

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rng(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27; return rng_state * 0x2545f4914f6cdd1dULL;
}
static float frand(void) { // uniform [-1,1)
    return (float)((rng() >> 40) * (1.0 / 8388608.0)) - 1.0f;
}

static int exactness(void) {
    // Rounding sweep: cvtps vs magic.
    long diffs = 0, total = 0;
    for (int i = -20000; i <= 20000; i++) {
        float v = i / 100.0f;
        total++; if (_mm_cvtss_si32(_mm_set_ss(v)) != nearest_int(v)) diffs++;
    }
    for (int k = -200; k < 200; k++) {
        float v = k + 0.5f;
        total++; if (_mm_cvtss_si32(_mm_set_ss(v)) != nearest_int(v)) diffs++;
    }
    for (int i = 0; i < 1000000; i++) {
        float v = frand() * 200.0f;
        total++; if (_mm_cvtss_si32(_mm_set_ss(v)) != nearest_int(v)) diffs++;
    }
    printf("rounding sweep: %ld values, %ld cvtps-vs-magic diffs\n", total, diffs);
    if (diffs) return 1;

    enum { NB = 4096 };
    float *x = malloc((size_t)NB * 256 * 4);
    Q8K *ref = malloc((size_t)NB * sizeof(Q8K));
    Q8K *got = malloc((size_t)NB * sizeof(Q8K));
    int nb = 0;
    // Edge blocks.
    #define EDGE(fill) do { float *b = x + (size_t)nb * 256; \
        for (int j = 0; j < 256; j++) { b[j] = 0.0f; } fill; nb++; } while (0)
    EDGE(;);
    EDGE(for (int j = 0; j < 256; j++) b[j] = -0.0f;);
    EDGE(b[7] = -3.5f;);                       // negative spike
    EDGE(b[0] = 2.0f; b[100] = -2.0f;);        // tie, + first
    EDGE(b[0] = -2.0f; b[100] = 2.0f;);        // tie, - first
    EDGE(for (int j = 0; j < 256; j++) b[j] = 1e-30f * (j % 7 - 3););
    EDGE(for (int j = 0; j < 256; j++) b[j] = 1e30f * (j % 5 - 2););
    EDGE(for (int j = 0; j < 256; j++) b[j] = 0.5f;);   // all equal
    EDGE(for (int j = 0; j < 256; j++) b[j] = -0.5f;);
    EDGE(b[255] = 1e-36f; b[0] = 5e-37f;);     // amax >= 2^-121, dust
    EDGE(for (int j = 0; j < 256; j++) b[j] = (j - 128) / 128.0f;);
    EDGE(b[3] = 127.0f; b[4] = -127.0f; b[5] = 63.5f; b[6] = -63.5f;);
    // Random blocks, 5 scales, some with injected ties/spikes.
    const float scales[5] = {1e-30f, 1e-8f, 1.0f, 1e8f, 1e30f};
    while (nb < NB) {
        float *b = x + (size_t)nb * 256;
        float s = scales[nb % 5];
        for (int j = 0; j < 256; j++) b[j] = frand() * s;
        if (nb % 7 == 0) { b[10] = 3.0f * s; b[200] = -3.0f * s; }
        if (nb % 11 == 0) b[42] = -9.0f * s;
        nb++;
    }
    quant_scalar(x, ref, NB);
    for (int vi = 0; vi < NV; vi++) {
        memset(got, 0x5a, (size_t)NB * sizeof(Q8K));
        int bad = VARIANTS[vi].fn(x, got, NB);
        if (bad) { printf("FAIL %s: guard flagged finite input\n", VARIANTS[vi].name); return 1; }
        for (int blk = 0; blk < NB; blk++) {
            int same = VARIANTS[vi].nobsums
                ? memcmp(&ref[blk], &got[blk], 260) == 0
                : memcmp(&ref[blk], &got[blk], sizeof(Q8K)) == 0;
            if (!same) {
                printf("FAIL %s block %d: d %g vs %g\n", VARIANTS[vi].name,
                       blk, ref[blk].d, got[blk].d);
                for (int j = 0; j < 256; j++)
                    if (ref[blk].qs[j] != got[blk].qs[j]) {
                        printf("  qs[%d] %d vs %d (x=%g)\n", j,
                               ref[blk].qs[j], got[blk].qs[j], x[blk * 256 + j]);
                        break;
                    }
                return 1;
            }
            if (VARIANTS[vi].nobsums)
                for (int b = 0; b < 16; b++)
                    if (got[blk].bsums[b] != 0x5a5a) {
                        printf("FAIL %s wrote bsums\n", VARIANTS[vi].name);
                        return 1;
                    }
        }
        printf("exact: %-14s memcmp-identical over %d blocks%s\n",
               VARIANTS[vi].name, NB, VARIANTS[vi].nobsums ? " (qs/d)" : "");
    }
    // Guard detection: NaN / +-inf must flag, finite must not.
    float blkbuf[256]; Q8K ob;
    const struct { const char *what; float v; int pos; } cases[4] = {
        {"NaN@0", NAN, 0}, {"NaN@255", NAN, 255},
        {"+inf@100", INFINITY, 100}, {"-inf@100", -INFINITY, 100}};
    for (int c = 0; c < 4; c++) {
        for (int j = 0; j < 256; j++) blkbuf[j] = 0.25f;
        blkbuf[cases[c].pos] = cases[c].v;
        int gs = v_guard_scalar(blkbuf, &ob, 1);
        int gv = v_guard_simd(blkbuf, &ob, 1);
        int gq = v_guard_qs(blkbuf, &ob, 1);
        printf("guard %-8s scalar=%d simd=%d qs=%d\n", cases[c].what, gs, gv, gq);
        if (!gs || !gv || !gq) { printf("FAIL guard missed %s\n", cases[c].what); return 1; }
    }
    // guard_qs operand-order holes: NaN+zeros (amax==0), all-NaN.
    for (int j = 0; j < 256; j++) blkbuf[j] = 0.0f;
    blkbuf[5] = NAN;
    int gq1 = v_guard_qs(blkbuf, &ob, 1);
    for (int j = 0; j < 256; j++) blkbuf[j] = NAN;
    int gq2 = v_guard_qs(blkbuf, &ob, 1);
    for (int j = 0; j < 256; j++) blkbuf[j] = 0.0f;
    int gq3 = v_guard_qs(blkbuf, &ob, 1);
    printf("guard_qs NaN+zeros=%d all-NaN=%d all-zero=%d\n", gq1, gq2, gq3);
    if (!gq1 || !gq2 || gq3) { printf("FAIL guard_qs hole\n"); return 1; }
    free(x); free(ref); free(got);
    return 0;
}

static double cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static volatile long sink;
static void bench_shape(int cols) {
    int blocks = cols / 256, ring = 32, rounds = 21, reps = 100;
    float *x = malloc((size_t)ring * cols * 4);
    Q8K *out = malloc((size_t)blocks * sizeof(Q8K));
    for (int i = 0; i < ring * cols; i++) x[i] = frand();
    for (int r = 0; r < ring; r++) // per-row scale variety
        for (int i = 0; i < cols; i++) x[r * cols + i] *= (1.0f + (r % 5));
    double (*ns)[64] = malloc(sizeof(double) * NV * 64);
    for (int round = 0; round < rounds; round++) {
        for (int t = 0; t < NV; t++) {
            int vi = (t + round) % NV; // rotate order
            double t0 = cpu_ns();
            for (int rep = 0; rep < reps; rep++)
                for (int r = 0; r < ring; r++)
                    VARIANTS[vi].fn(x + (size_t)r * cols, out, blocks);
            double t1 = cpu_ns();
            sink += out[0].qs[round & 255] + out[blocks - 1].bsums[0];
            ns[vi][round] = (t1 - t0) / (double)(reps * ring * blocks);
        }
    }
    printf("\ncols=%d (%d blocks/row) [VM t1] CPU-time, %d rounds rotated\n",
           cols, blocks, rounds);
    printf("%-14s %10s %12s %12s\n", "variant", "ns/block", "vs base", "paired med");
    int base_i = 1;
    for (int vi = 0; vi < NV; vi++) {
        double tmp[64]; memcpy(tmp, ns[vi], sizeof(double) * rounds);
        double med = median(tmp, rounds);
        double ratios[64];
        for (int r = 0; r < rounds; r++) ratios[r] = ns[base_i][r] / ns[vi][r];
        double pr = median(ratios, rounds);
        double btmp[64]; memcpy(btmp, ns[base_i], sizeof(double) * rounds);
        printf("%-14s %10.1f %11.3fx %11.3fx\n", VARIANTS[vi].name, med,
               median(btmp, rounds) / med, pr);
    }
    // Named paired ratios for hypothesis checks.
    const struct { const char *label; int a, b; } pairs[] = {
        {"cvt/base", 3, 1}, {"cvt_sad/cvt", 4, 3},
        {"cvt_sad_fused/cvt_sad", 5, 4}, {"cvt_nobsums/cvt_sad_fused", 7, 5},
        {"cvt_pack256/cvt_sad_fused", 6, 5}, {"cvt_sad_x2/cvt_sad_fused", 8, 5},
        {"guard_scalar/cvt_sad_fused", 9, 5}, {"guard_simd/cvt_sad_fused", 10, 5},
        {"baseAA/base", 2, 1}, {"cvt_sad_fused/base", 5, 1},
        {"cvt_pack256/base", 6, 1}, {"guard_qs/cvt_sad_fused", 11, 5},
        {"guard_qs/guard_simd", 11, 10},
    };
    for (unsigned p = 0; p < sizeof pairs / sizeof pairs[0]; p++) {
        double ratios[64];
        for (int r = 0; r < rounds; r++)
            ratios[r] = ns[pairs[p].b][r] / ns[pairs[p].a][r];
        double lo = ratios[0], hi = ratios[0];
        for (int r = 0; r < rounds; r++) {
            if (ratios[r] < lo) lo = ratios[r];
            if (ratios[r] > hi) hi = ratios[r];
        }
        printf("paired %-28s median %.3fx  range [%.3f, %.3f]\n",
               pairs[p].label, median(ratios, rounds), lo, hi);
    }
    free(x); free(out); free(ns);
}

int main(void) {
    if (!__builtin_cpu_supports("avx2")) { printf("no avx2\n"); return 1; }
    if (exactness()) return 1;
    bench_shape(1024);
    bench_shape(3072);
    printf("sink=%ld\n", sink);
    return 0;
}
