/* Q5_K matvec engine candidate (s481). See README.md / cand.h.
 * f16_to_f32 / scale_min duplicated from kernels-q5k/q5k.c (s437)
 * because they are static there and that dir is read-only for
 * s481; semantics identical. Unpack sequence mirrors s437
 * block_s_avx2 / s439 matmat; the change is one h-reduce per
 * block (vector S accumulator) plus R-row interleave sharing
 * activation loads. */
#include "cand.h"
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
/* One sub-block J (literal) for R interleaved rows; names blk/qh/
 * sc/svec/mask0f/mask01/ones16/q/b are the caller's. Literal J
 * gives immediate shifts/offsets: the rolled-j version
 * materialised a shift-count vector per j and spilled ymm state
 * at R>=2 (run1: r2/r4 slower than base, 12/30 stack vmovs). */
#define JSTEP(R, J)                                                           \
    {                                                                         \
        const __m256i qv = _mm256_loadu_si256(                                \
            (const __m256i *)(q + b * Q5K_QK + 32 * (J)));                    \
        for (int k = 0; k < (R); k++) {                                       \
            __m256i qs = _mm256_loadu_si256(                                  \
                (const __m256i *)(blk[k] + 48 + 32 * ((J) / 2)));             \
            __m256i low = ((J) % 2 == 0)                                      \
                ? _mm256_and_si256(qs, mask0f)                                \
                : _mm256_and_si256(_mm256_srli_epi16(qs, 4), mask0f);         \
            __m256i high = _mm256_slli_epi16(                                 \
                _mm256_and_si256(_mm256_srli_epi16(qh[k], (J)), mask01), 4);  \
            __m256i u = _mm256_or_si256(low, high); /* 0..31 */               \
            /* pair sums fit i16: |2*31*127| = 7874, no saturation */         \
            __m256i pairs = _mm256_maddubs_epi16(u, qv);                      \
            __m256i dot8 = _mm256_madd_epi16(pairs, ones16);                  \
            svec[k] = _mm256_add_epi32(                                       \
                svec[k],                                                      \
                _mm256_mullo_epi32(dot8, _mm256_set1_epi32(sc[k][J])));       \
        }                                                                     \
    }

/* Rows r0..r0+R-1 (caller guarantees r0+R <= rows), all blocks.
 * S per row accumulated as epi32 vector: one h-reduce per
 * (row, block) instead of s437's 8. Exact integers, so grouping
 * cannot change S. Epilogue identical to q5k_matvec_q8. */
#define DEFINE_ROWS(R)                                                        \
__attribute__((target("avx2")))                                               \
static void matvec_rows_##R(const uint8_t *w, const int8_t *q,                \
                            const float *d_q8, const int32_t *sub_sums,       \
                            float *y, int rows, int cols, int r0) {           \
    const int nb = cols / Q5K_QK;                                             \
    const __m256i mask0f = _mm256_set1_epi8(0x0f);                            \
    const __m256i mask01 = _mm256_set1_epi8(0x01);                            \
    const __m256i ones16 = _mm256_set1_epi16(1);                              \
    (void)rows;                                                               \
    float acc[R];                                                             \
    for (int k = 0; k < R; k++) acc[k] = 0.0f;                                \
    for (int b = 0; b < nb; b++) {                                            \
        const uint8_t *blk[R];                                                \
        float d[R], dmin[R];                                                  \
        int sc[R][8], mn[R][8];                                               \
        __m256i svec[R], qh[R];                                               \
        for (int k = 0; k < R; k++) {                                         \
            blk[k] = w + ((size_t)(r0 + k) * nb + b) * Q5K_BLOCK_BYTES;       \
            d[k] = f16_to_f32(load_u16(blk[k]));                              \
            dmin[k] = f16_to_f32(load_u16(blk[k] + 2));                       \
            for (int j = 0; j < 8; j++)                                       \
                scale_min(blk[k] + 4, j, &sc[k][j], &mn[k][j]);               \
            svec[k] = _mm256_setzero_si256();                                 \
            qh[k] = _mm256_loadu_si256((const __m256i *)(blk[k] + 16));       \
        }                                                                     \
        JSTEP(R, 0) JSTEP(R, 1) JSTEP(R, 2) JSTEP(R, 3)                       \
        JSTEP(R, 4) JSTEP(R, 5) JSTEP(R, 6) JSTEP(R, 7)                       \
        for (int k = 0; k < R; k++) {                                         \
            __m128i lo = _mm256_castsi256_si128(svec[k]);                     \
            __m128i hi = _mm256_extracti128_si256(svec[k], 1);                \
            __m128i sum4 = _mm_add_epi32(lo, hi);                             \
            sum4 = _mm_hadd_epi32(sum4, sum4);                                \
            sum4 = _mm_hadd_epi32(sum4, sum4);                                \
            const int32_t s = _mm_cvtsi128_si32(sum4);                        \
            int32_t m = 0;                                                    \
            for (int j = 0; j < 8; j++) m += mn[k][j] * sub_sums[b * 8 + j];  \
            acc[k] += d_q8[b] * (d[k] * (float)s - dmin[k] * (float)m);       \
        }                                                                     \
    }                                                                         \
    for (int k = 0; k < R; k++) y[r0 + k] = acc[k];                           \
}

DEFINE_ROWS(1)
DEFINE_ROWS(2)
DEFINE_ROWS(4)
#endif /* HAVE_AVX2_TARGET */

void q5k_matvec_cand(const uint8_t *w, const int8_t *q, const float *d_q8,
                     const int32_t *sub_sums, float *y, int rows, int cols,
                     int row_width) {
#if HAVE_AVX2_TARGET
    if (__builtin_cpu_supports("avx2")) {
        int r0 = 0;
        if (row_width == 2 || row_width == 4) {
            for (; r0 + row_width <= rows; r0 += row_width) {
                if (row_width == 2)
                    matvec_rows_2(w, q, d_q8, sub_sums, y, rows, cols, r0);
                else
                    matvec_rows_4(w, q, d_q8, sub_sums, y, rows, cols, r0);
            }
        }
        for (; r0 < rows; r0++)
            matvec_rows_1(w, q, d_q8, sub_sums, y, rows, cols, r0);
        return;
    }
#endif
    /* No AVX2: exact fallback, s437 scalar kernel. */
    q5k_matvec_q8(w, q, d_q8, sub_sums, y, rows, cols, 1);
}
