/* Q8_0 dequant / matvec / dispatch probe (s438). See q8.h / README.md.
 * Scalar kernels carry no-tree-vectorize so the paired bench compares
 * a true scalar path against the AVX2 path in the same binary. */
#include "q8.h"

#include <math.h>
#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define Q8_HAVE_AVX2_TARGET 1
#else
#define Q8_HAVE_AVX2_TARGET 0
#endif

#define SCALAR __attribute__((optimize("no-tree-vectorize")))

/* Exact f16 -> f32 (all f16 values are exactly representable in f32).
 * Same decoder as kernels-q5k/q5k.c. */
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

SCALAR void q8_dequant_row(const uint8_t *blocks, float *y, int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = blocks + (size_t)b * Q8_BLOCK_BYTES;
        float d = f16_to_f32(load_u16(blk));
        float *out = y + (size_t)b * Q8_QK;
        for (int i = 0; i < Q8_QK; i++)
            out[i] = d * (float)(int8_t)blk[2 + i];
    }
}

SCALAR void q8_matvec_f32(const uint8_t *w, const float *x, float *y,
                          int rows, int cols) {
    int per_row = cols / Q8_QK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * Q8_BLOCK_BYTES;
            const float *xb = x + b * Q8_QK;
            float d = f16_to_f32(load_u16(blk));
            for (int i = 0; i < Q8_QK; i++)
                acc += (d * (float)(int8_t)blk[2 + i]) * xb[i];
        }
        y[r] = acc;
    }
}

SCALAR void q8_quantize_act(const float *x, int8_t *q, float *d_q8,
                            int cols) {
    int nb = cols / Q8_QK;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * Q8_QK;
        float amax = 0.0f;
        for (int i = 0; i < Q8_QK; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d == 0.0f) ? 0.0f : 1.0f / d;
        d_q8[b] = d;
        for (int i = 0; i < Q8_QK; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[b * Q8_QK + i] = (int8_t)v;
        }
    }
}

/* Exact per-block S = sum(qs_i * q_i); |S| <= 32*128*127 = 520192. */
SCALAR static int32_t block_s_scalar(const uint8_t *blk, const int8_t *q) {
    int32_t s = 0;
    for (int i = 0; i < Q8_QK; i++)
        s += (int32_t)(int8_t)blk[2 + i] * (int32_t)q[i];
    return s;
}

#if Q8_HAVE_AVX2_TARGET
__attribute__((target("avx2")))
static int32_t block_s_avx2(const uint8_t *blk, const int8_t *q) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
    __m256i qv = _mm256_loadu_si256((const __m256i *)q);
    /* ggml sign trick: maddubs takes unsigned x signed.
     * aw = |w| as u8 (|-128| = 128), sq = q with w's sign folded in.
     * Pair sums |2*128*127| = 32512 < 32767: no saturation. */
    __m256i aw = _mm256_sign_epi8(w, w);
    __m256i sq = _mm256_sign_epi8(qv, w);
    __m256i pairs = _mm256_maddubs_epi16(aw, sq);
    __m256i dot8 = _mm256_madd_epi16(pairs, ones16);
    __m128i lo = _mm256_castsi256_si128(dot8);
    __m128i hi = _mm256_extracti128_si256(dot8, 1);
    __m128i sum4 = _mm_add_epi32(lo, hi);
    sum4 = _mm_hadd_epi32(sum4, sum4);
    sum4 = _mm_hadd_epi32(sum4, sum4);
    return _mm_cvtsi128_si32(sum4);
}
#endif

const char *q8_cpu_path(void) {
#if Q8_HAVE_AVX2_TARGET
    return __builtin_cpu_supports("avx2") ? "avx2" : "scalar";
#else
    return "scalar";
#endif
}

void q8_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                  float *y, int rows, int cols, int force_scalar) {
    int per_row = cols / Q8_QK;
    int use_avx2 = 0;
#if Q8_HAVE_AVX2_TARGET
    use_avx2 = !force_scalar && __builtin_cpu_supports("avx2");
#endif
    (void)force_scalar;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * Q8_BLOCK_BYTES;
            float d_w = f16_to_f32(load_u16(blk));
            int32_t s;
#if Q8_HAVE_AVX2_TARGET
            s = use_avx2 ? block_s_avx2(blk, q + b * Q8_QK)
                         : block_s_scalar(blk, q + b * Q8_QK);
#else
            s = block_s_scalar(blk, q + b * Q8_QK);
#endif
            acc += (d_w * d_q8[b]) * (float)s;
        }
        y[r] = acc;
    }
}

int q8_dispatch_matvec_f32(int type_id, const uint8_t *w, const float *x,
                           float *y, int rows, int cols) {
    if (type_id != Q8_TYPE_ID) return -1;
    if (rows <= 0 || cols <= 0 || cols % Q8_QK != 0) return -2;
    q8_matvec_f32(w, x, y, rows, cols);
    return 0;
}

int q8_dispatch_matvec_q8(int type_id, const uint8_t *w, const int8_t *q,
                          const float *d_q8, float *y, int rows, int cols,
                          int force_scalar) {
    if (type_id != Q8_TYPE_ID) return -1;
    if (rows <= 0 || cols <= 0 || cols % Q8_QK != 0) return -2;
    q8_matvec_q8(w, q, d_q8, y, rows, cols, force_scalar);
    return 0;
}
