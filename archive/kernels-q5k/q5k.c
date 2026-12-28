/* Q5_K dequant / matvec / dispatch probe (s437). See q5k.h / README.md.
 * Scalar kernels carry no-tree-vectorize so the paired bench compares
 * a true scalar path against the AVX2 path in the same binary. */
#include "q5k.h"

#include <math.h>
#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define Q5K_HAVE_AVX2_TARGET 1
#else
#define Q5K_HAVE_AVX2_TARGET 0
#endif

#define SCALAR __attribute__((optimize("no-tree-vectorize")))

/* Exact f16 -> f32 (all f16 values are exactly representable in f32). */
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else { /* subnormal: normalize */
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13); /* inf / nan */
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

static int u_at(const uint8_t *block, int i) {
    int j = i / 32, lane = i % 32;
    uint8_t byte = block[48 + 32 * (j / 2) + lane];
    int low = (j % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
    int high = (block[16 + lane] >> j) & 1;
    return low | (high << 4);
}

SCALAR void q5k_dequant_row(const uint8_t *blocks, float *y, int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = blocks + (size_t)b * Q5K_BLOCK_BYTES;
        float d = f16_to_f32(load_u16(blk));
        float dmin = f16_to_f32(load_u16(blk + 2));
        float *out = y + (size_t)b * Q5K_QK;
        for (int j = 0; j < 8; j++) {
            int sc, mn;
            scale_min(blk + 4, j, &sc, &mn);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)mn;
            for (int lane = 0; lane < 32; lane++)
                out[32 * j + lane] = d1 * (float)u_at(blk, 32 * j + lane) - m1;
        }
    }
}

SCALAR void q5k_matvec_f32(const uint8_t *w, const float *x, float *y,
                           int rows, int cols) {
    int per_row = cols / Q5K_QK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * Q5K_BLOCK_BYTES;
            const float *xb = x + b * Q5K_QK;
            float d = f16_to_f32(load_u16(blk));
            float dmin = f16_to_f32(load_u16(blk + 2));
            for (int j = 0; j < 8; j++) {
                int sc, mn;
                scale_min(blk + 4, j, &sc, &mn);
                float d1 = d * (float)sc;
                float m1 = dmin * (float)mn;
                for (int lane = 0; lane < 32; lane++) {
                    int i = 32 * j + lane;
                    acc += (d1 * (float)u_at(blk, i) - m1) * xb[i];
                }
            }
        }
        y[r] = acc;
    }
}

SCALAR void q5k_quantize_act(const float *x, int8_t *q, float *d_q8,
                             int32_t *sub_sums, int cols) {
    int nb = cols / Q5K_QK;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * Q5K_QK;
        float amax = 0.0f;
        for (int i = 0; i < Q5K_QK; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d == 0.0f) ? 0.0f : 1.0f / d;
        d_q8[b] = d;
        for (int j = 0; j < 8; j++) {
            int32_t sum = 0;
            for (int lane = 0; lane < 32; lane++) {
                int i = 32 * j + lane;
                int v = (int)lrintf(xb[i] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                q[b * Q5K_QK + i] = (int8_t)v;
                sum += v;
            }
            sub_sums[b * 8 + j] = sum;
        }
    }
}

/* Exact per-block S (M comes from precomputed sub_sums). */
SCALAR static int32_t block_s_scalar(const uint8_t *blk, const int8_t *q) {
    int32_t s = 0;
    for (int j = 0; j < 8; j++) {
        int sc, mn;
        scale_min(blk + 4, j, &sc, &mn);
        int32_t dot = 0;
        for (int lane = 0; lane < 32; lane++)
            dot += u_at(blk, 32 * j + lane) * (int32_t)q[32 * j + lane];
        s += sc * dot;
    }
    return s;
}

#if Q5K_HAVE_AVX2_TARGET
__attribute__((target("avx2")))
static int32_t block_s_avx2(const uint8_t *blk, const int8_t *q) {
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 16));
    int32_t s = 0;
    for (int j = 0; j < 8; j++) {
        int sc, mn;
        scale_min(blk + 4, j, &sc, &mn);
        __m256i qs = _mm256_loadu_si256(
            (const __m256i *)(blk + 48 + 32 * (j / 2)));
        __m256i low = (j % 2 == 0)
            ? _mm256_and_si256(qs, mask0f)
            : _mm256_and_si256(_mm256_srli_epi16(qs, 4), mask0f);
        /* bit j of each qh byte -> 0x10 in that byte */
        __m256i high = _mm256_slli_epi16(
            _mm256_and_si256(
                _mm256_srl_epi16(qh, _mm_set_epi64x(0, j)), mask01),
            4);
        __m256i u = _mm256_or_si256(low, high); /* 0..31 per byte */
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
        /* pair sums fit i16: |2*31*127| = 7874 < 32767, no saturation */
        __m256i pairs = _mm256_maddubs_epi16(u, qv);
        __m256i dot8 = _mm256_madd_epi16(pairs, ones16);
        __m128i lo = _mm256_castsi256_si128(dot8);
        __m128i hi = _mm256_extracti128_si256(dot8, 1);
        __m128i sum4 = _mm_add_epi32(lo, hi);
        sum4 = _mm_hadd_epi32(sum4, sum4);
        sum4 = _mm_hadd_epi32(sum4, sum4);
        s += sc * _mm_cvtsi128_si32(sum4);
    }
    return s;
}
#endif

const char *q5k_cpu_path(void) {
#if Q5K_HAVE_AVX2_TARGET
    return __builtin_cpu_supports("avx2") ? "avx2" : "scalar";
#else
    return "scalar";
#endif
}

void q5k_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                   const int32_t *sub_sums, float *y, int rows, int cols,
                   int force_scalar) {
    int per_row = cols / Q5K_QK;
    int use_avx2 = 0;
#if Q5K_HAVE_AVX2_TARGET
    use_avx2 = !force_scalar && __builtin_cpu_supports("avx2");
#endif
    (void)force_scalar;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * Q5K_BLOCK_BYTES;
            float d = f16_to_f32(load_u16(blk));
            float dmin = f16_to_f32(load_u16(blk + 2));
            int32_t s;
#if Q5K_HAVE_AVX2_TARGET
            s = use_avx2 ? block_s_avx2(blk, q + b * Q5K_QK)
                         : block_s_scalar(blk, q + b * Q5K_QK);
#else
            s = block_s_scalar(blk, q + b * Q5K_QK);
#endif
            int32_t m = 0;
            for (int j = 0; j < 8; j++) {
                int sc, mn;
                scale_min(blk + 4, j, &sc, &mn);
                m += mn * sub_sums[b * 8 + j];
            }
            acc += d_q8[b] * (d * (float)s - dmin * (float)m);
        }
        y[r] = acc;
    }
}

int q5k_dispatch_matvec_f32(int type_id, const uint8_t *w, const float *x,
                            float *y, int rows, int cols) {
    if (type_id != Q5K_TYPE_ID) return -1;
    if (rows <= 0 || cols <= 0 || cols % Q5K_QK != 0) return -2;
    q5k_matvec_f32(w, x, y, rows, cols);
    return 0;
}
