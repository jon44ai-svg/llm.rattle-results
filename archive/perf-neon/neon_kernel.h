/* s134 reference NEON SDOT block dots (design: DESIGN.md).
 *
 * Same source, two backends:
 *  - __aarch64__ + __ARM_FEATURE_DOTPROD: real arm_neon.h intrinsics.
 *  - otherwise: portable emulation of exactly the intrinsics used, so
 *    the kernel logic runs and is oracle-checked on x86 [VM]. Emulation
 *    proves arithmetic/layout only; it says nothing about phone speed.
 *
 * Layouts are the s135 repack contract proposed in DESIGN.md:
 *  Q4: nibbles subblock-major, qs[j*16 + k] low nibble = u[j*32+k],
 *      high nibble = u[j*32+16+k], j=0..7. scales/mins u8[8] (values
 *      are the unpacked 6-bit Q4_K scale/min, 0..63).
 *  Q6: centered i8 c[i] = u[i]-32 in activation order, scales i8[16]
 *      (one per 16-elem subblock).
 * Activation: Q8_K qs i8[256] in [-127,127], bsums i16[16] (sum of
 * each 16-elem group), as in perf-intdot.
 *
 * SDOT is signed x signed, so Q4 centers u' = u-8 in [-8,7] and the
 * +8*sum(q) correction is folded into the scalar epilogue via bsums.
 * No saturation anywhere: worst |S| = 8*63*32*15*127 = 30.7M and
 * |T| <= 16*127*16*32*127 = 132M, both far inside i32 (unlike the
 * AVX2 maddubs i16 pair-sum bound the proved x86 crate carries).
 */
#ifndef PERF_NEON_KERNEL_H
#define PERF_NEON_KERNEL_H

#include <stdint.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#else
#include <string.h> /* memcpy, emulation only */
/* ---- portable emulation of the used NEON subset (x86 check only) ---- */
typedef struct { int8_t v[16]; } int8x16_t;
typedef struct { uint8_t v[16]; } uint8x16_t;
typedef struct { int32_t v[4]; } int32x4_t;

static inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t r; memcpy(r.v, p, 16); return r;
}
static inline int8x16_t vld1q_s8(const int8_t *p) {
    int8x16_t r; memcpy(r.v, p, 16); return r;
}
static inline int32x4_t vdupq_n_s32(int32_t x) {
    int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = x; return r;
}
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = a.v[i] & b.v[i];
    return r;
}
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = a.v[i] >> n;
    return r;
}
static inline int8x16_t vreinterpretq_s8_u8(uint8x16_t a) {
    int8x16_t r; memcpy(r.v, a.v, 16); return r;
}
static inline int8x16_t vsubq_s8(int8x16_t a, int8x16_t b) {
    int8x16_t r;
    for (int i = 0; i < 16; i++) r.v[i] = (int8_t)(a.v[i] - b.v[i]);
    return r;
}
static inline int8x16_t vdupq_n_s8(int8_t x) {
    int8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = x; return r;
}
/* SDOT: lane l += sum_{t=0..3} a[4l+t] * b[4l+t] */
static inline int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int l = 0; l < 4; l++)
        for (int t = 0; t < 4; t++)
            acc.v[l] += (int32_t)a.v[4 * l + t] * b.v[4 * l + t];
    return acc;
}
/* VPADD: [a0+a1, a2+a3, b0+b1, b2+b3] */
static inline int32x4_t vpaddq_s32(int32x4_t a, int32x4_t b) {
    int32x4_t r = {{a.v[0] + a.v[1], a.v[2] + a.v[3],
                    b.v[0] + b.v[1], b.v[2] + b.v[3]}};
    return r;
}
static inline int32x4_t vmlaq_s32(int32x4_t acc, int32x4_t a, int32x4_t b) {
    for (int i = 0; i < 4; i++) acc.v[i] += a.v[i] * b.v[i];
    return acc;
}
static inline int32_t vaddvq_s32(int32x4_t a) {
    return a.v[0] + a.v[1] + a.v[2] + a.v[3];
}
static inline int32_t vgetq_lane_s32(int32x4_t a, int lane) {
    return a.v[lane];
}
static inline uint8x16_t vdupq_n_u8(uint8_t x) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = x; return r;
}
#endif /* emulation */

static inline int32x4_t mk4(int32_t a, int32_t b, int32_t c, int32_t d) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t r = {a, b, c, d};
#else
    int32x4_t r = {{a, b, c, d}};
#endif
    return r;
}

/* Horizontal sum of one subblock accumulator (4 partial lanes). */
static inline int32_t hsum4(int32x4_t a) { return vaddvq_s32(a); }

/* Q4_K block: returns S = sum_j scale_j * D_j and
 * M = sum_j min_j * (bsums[2j] + bsums[2j+1]), D_j = sum u*q over
 * subblock j. Caller epilogue (perf-intdot): dot += d_q8*(d*S-dmin*M).
 * 16 SDOT + 32 unpack ops per 256-block; see DESIGN.md op counts. */
static inline void q4k_block_dot_neon(const uint8_t *qs,
                                      const uint8_t *scales,
                                      const uint8_t *mins,
                                      const int8_t *q,
                                      const int16_t *bsums,
                                      int32_t *out_s, int32_t *out_m) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    int32x4_t acc[8];
    for (int j = 0; j < 8; j++) {
        uint8x16_t packed = vld1q_u8(qs + j * 16);
        int8x16_t lo = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
        int8x16_t hi = vsubq_s8(
            vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
        int32x4_t a = vdupq_n_s32(0);
        a = vdotq_s32(a, lo, vld1q_s8(q + j * 32));
        a = vdotq_s32(a, hi, vld1q_s8(q + j * 32 + 16));
        acc[j] = a; /* lanes: 4-elem partials of D'_j = D_j - 8*bsum32_j */
    }
    /* Pairwise-reduce 8 accs to D'[0..7] in two registers, then one
     * vector scale-multiply-accumulate + one horizontal sum per block
     * instead of 8 horizontal sums. */
    int32x4_t p0 = vpaddq_s32(acc[0], acc[1]); /* [D'0a,D'0b,D'1a,D'1b] */
    int32x4_t p1 = vpaddq_s32(acc[2], acc[3]);
    int32x4_t p2 = vpaddq_s32(acc[4], acc[5]);
    int32x4_t p3 = vpaddq_s32(acc[6], acc[7]);
    int32x4_t dlo = vpaddq_s32(p0, p1); /* [D'0, D'1, D'2, D'3] */
    int32x4_t dhi = vpaddq_s32(p2, p3); /* [D'4, D'5, D'6, D'7] */
    int32x4_t slo = mk4(scales[0], scales[1], scales[2], scales[3]);
    int32x4_t shi = mk4(scales[4], scales[5], scales[6], scales[7]);
    int32_t s = hsum4(vmlaq_s32(vmlaq_s32(vdupq_n_s32(0), dlo, slo),
                                 dhi, shi));
    int32_t m = 0;
    for (int j = 0; j < 8; j++) {
        int32_t bsum32 = (int32_t)bsums[2 * j] + bsums[2 * j + 1];
        s += 8 * (int32_t)scales[j] * bsum32; /* u = u' + 8 correction */
        m += (int32_t)mins[j] * bsum32;
    }
    *out_s = s;
    *out_m = m;
}

/* Q6_K block (repacked centered c = u-32): returns
 * T = sum_j scale_j * D_j, j=0..15, D_j over 16 elems.
 * Caller epilogue: dot += (d_q8 * d) * T. 16 SDOT, zero unpack. */
static inline int32_t q6k_block_dot_neon(const int8_t *c,
                                         const int8_t *scales,
                                         const int8_t *q) {
    int32x4_t acc[16];
    for (int j = 0; j < 16; j++)
        acc[j] = vdotq_s32(vdupq_n_s32(0), vld1q_s8(c + j * 16),
                           vld1q_s8(q + j * 16));
    /* Same pairwise tree: 16 accs -> D[0..15] in 4 registers. */
    int32x4_t d[4];
    for (int g = 0; g < 4; g++) {
        int32x4_t p0 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
        int32x4_t p1 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
        d[g] = vpaddq_s32(p0, p1);
    }
    int32x4_t t = vdupq_n_s32(0);
    for (int g = 0; g < 4; g++) {
        int32x4_t sv = mk4(scales[4 * g], scales[4 * g + 1],
                            scales[4 * g + 2], scales[4 * g + 3]);
        t = vmlaq_s32(t, d[g], sv);
    }
    return hsum4(t);
}

#endif
