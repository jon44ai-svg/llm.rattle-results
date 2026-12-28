/* Q5_K prefill matmat (s439). See matmat.h / README.md.
 * f16_to_f32 / scale_min duplicated from kernels-q5k/q5k.c (s437)
 * because they are static there and that dir is read-only for s439;
 * semantics identical. Unpack sequence mirrors s437 block_s_avx2. */
#include "matmat.h"
#include "q5k.h"

#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HAVE_AVX2_TARGET 1
#else
#define HAVE_AVX2_TARGET 0
#endif

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static uint16_t load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

/* ggml get_scale_min_k4: 6-bit scale/min for sub-block j (0..7). */
static void scale_min(const uint8_t *packed, int j, int *sc, int *mn) {
    if (j < 4) {
        *sc = packed[j] & 63;
        *mn = packed[j + 4] & 63;
    } else {
        *sc = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
        *mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
    }
}

#if HAVE_AVX2_TARGET
/* One token tile of TILE tokens starting at t0, all rows.
 * S accumulated as epi32 vector per token: one h-reduce per
 * (row, block, token) instead of s437's 8. Exact integers, so
 * grouping cannot change S. Epilogue identical to q5k_matvec_q8. */
#define DEFINE_TILE(TILE)                                                     \
__attribute__((target("avx2")))                                               \
static void matmat_tile_##TILE(const uint8_t *w, const int8_t *q,             \
                               const float *d_q8, const int32_t *sub_sums,    \
                               float *y, int rows, int cols, int t0) {        \
    const int nb = cols / Q5K_QK;                                             \
    const __m256i mask0f = _mm256_set1_epi8(0x0f);                            \
    const __m256i mask01 = _mm256_set1_epi8(0x01);                            \
    const __m256i ones16 = _mm256_set1_epi16(1);                              \
    for (int r = 0; r < rows; r++) {                                          \
        float acc[TILE];                                                      \
        for (int t = 0; t < TILE; t++) acc[t] = 0.0f;                         \
        for (int b = 0; b < nb; b++) {                                        \
            const uint8_t *blk =                                              \
                w + ((size_t)r * nb + b) * Q5K_BLOCK_BYTES;                   \
            const float d = f16_to_f32(load_u16(blk));                        \
            const float dmin = f16_to_f32(load_u16(blk + 2));                 \
            int sc[8], mn[8];                                                 \
            for (int j = 0; j < 8; j++) scale_min(blk + 4, j, &sc[j], &mn[j]);\
            __m256i svec[TILE];                                               \
            for (int t = 0; t < TILE; t++) svec[t] = _mm256_setzero_si256();  \
            const __m256i qh =                                                \
                _mm256_loadu_si256((const __m256i *)(blk + 16));              \
            for (int j = 0; j < 8; j++) {                                     \
                __m256i qs = _mm256_loadu_si256(                              \
                    (const __m256i *)(blk + 48 + 32 * (j / 2)));              \
                __m256i low = (j % 2 == 0)                                    \
                    ? _mm256_and_si256(qs, mask0f)                            \
                    : _mm256_and_si256(_mm256_srli_epi16(qs, 4), mask0f);     \
                __m256i high = _mm256_slli_epi16(                             \
                    _mm256_and_si256(                                         \
                        _mm256_srl_epi16(qh, _mm_set_epi64x(0, j)), mask01),  \
                    4);                                                       \
                __m256i u = _mm256_or_si256(low, high); /* 0..31 */           \
                __m256i scv = _mm256_set1_epi32(sc[j]);                       \
                for (int t = 0; t < TILE; t++) {                              \
                    const int8_t *qp = q + (size_t)(t0 + t) * cols +          \
                                       b * Q5K_QK + 32 * j;                    \
                    __m256i qv = _mm256_loadu_si256((const __m256i *)qp);     \
                    /* pair sums fit i16: |2*31*127| = 7874, no saturation */ \
                    __m256i pairs = _mm256_maddubs_epi16(u, qv);              \
                    __m256i dot8 = _mm256_madd_epi16(pairs, ones16);          \
                    svec[t] = _mm256_add_epi32(                               \
                        svec[t], _mm256_mullo_epi32(dot8, scv));              \
                }                                                             \
            }                                                                 \
            for (int t = 0; t < TILE; t++) {                                  \
                __m128i lo = _mm256_castsi256_si128(svec[t]);                 \
                __m128i hi = _mm256_extracti128_si256(svec[t], 1);            \
                __m128i sum4 = _mm_add_epi32(lo, hi);                         \
                sum4 = _mm_hadd_epi32(sum4, sum4);                            \
                sum4 = _mm_hadd_epi32(sum4, sum4);                            \
                const int32_t s = _mm_cvtsi128_si32(sum4);                    \
                const int32_t *ss =                                           \
                    sub_sums + ((size_t)(t0 + t) * nb + b) * 8;               \
                int32_t m = 0;                                                \
                for (int j = 0; j < 8; j++) m += mn[j] * ss[j];               \
                acc[t] += d_q8[(size_t)(t0 + t) * nb + b] *                   \
                          (d * (float)s - dmin * (float)m);                   \
            }                                                                 \
        }                                                                     \
        for (int t = 0; t < TILE; t++)                                        \
            y[(size_t)(t0 + t) * rows + r] = acc[t];                          \
    }                                                                         \
}

DEFINE_TILE(1)
DEFINE_TILE(4)
DEFINE_TILE(8)
DEFINE_TILE(16)
#endif /* HAVE_AVX2_TARGET */

void q5k_matmat_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                   const int32_t *sub_sums, float *y, int rows, int cols,
                   int tokens, int tile) {
    const int nb = cols / Q5K_QK;
#if HAVE_AVX2_TARGET
    if (__builtin_cpu_supports("avx2")) {
        int t0 = 0;
        if (tile == 4 || tile == 8 || tile == 16) {
            for (; t0 + tile <= tokens; t0 += tile) {
                if (tile == 4)
                    matmat_tile_4(w, q, d_q8, sub_sums, y, rows, cols, t0);
                else if (tile == 8)
                    matmat_tile_8(w, q, d_q8, sub_sums, y, rows, cols, t0);
                else
                    matmat_tile_16(w, q, d_q8, sub_sums, y, rows, cols, t0);
            }
        }
        for (; t0 < tokens; t0++)
            matmat_tile_1(w, q, d_q8, sub_sums, y, rows, cols, t0);
        return;
    }
#endif
    /* No AVX2: exact fallback, decode matvec per token. */
    for (int t = 0; t < tokens; t++)
        q5k_matvec_q8(w, q + (size_t)t * cols, d_q8 + (size_t)t * nb,
                      sub_sums + (size_t)t * nb * 8, y + (size_t)t * rows,
                      rows, cols, 1);
}
