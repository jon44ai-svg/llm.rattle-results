/* s541 MoE expert matvec Q6_K probe. Synthetic blocks only.
 * Q6_K block: ql[128] qh[64] scales i8[16] d f16 = 210 B / 256 elem.
 * Element i: half=i/128, lane=(i%128)%32, quadrant=(i%128)/32;
 *   ql byte = blk[64*half + (quadrant odd ? 32 : 0) + lane],
 *   low nibble if quadrant<2 else high nibble;
 *   high 2 bits = (blk[128+32*half+lane] >> 2*quadrant) & 3;
 *   u = low | high<<4 in [0,63]; w = (d*sc[i/16]) * (u-32).
 * Variants: scalar f32, AVX2 f32 unpack+FMA, AVX2 i8 maddubs with
 * per-256 activation quantisation (Q8_K-style). No VNNI. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BLK_BYTES 210
#define H 2048 /* hidden, scenario A */
#define M 768  /* MoE intermediate, scenario A */
#define KEXP 8

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, frac = h & 0x3ffu, bits;
    if (exp == 0) bits = sign | (frac << 13); /* only d=2^-10 used */
    else bits = sign | ((exp + 112u) << 23) | (frac << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

/* Fill a rows x cols Q6_K tensor with synthetic blocks. */
static uint8_t *gen_tensor(int rows, int cols) {
    size_t nblk = (size_t)rows * (cols / 256);
    uint8_t *p = malloc(nblk * BLK_BYTES);
    for (size_t i = 0; i < nblk * BLK_BYTES; i++) p[i] = rnd() & 0xff;
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *blk = p + b * BLK_BYTES;
        for (int j = 0; j < 16; j++)
            blk[192 + j] = (uint8_t)(int8_t)((int)(rnd() % 17) - 8);
        blk[208] = 0x00; blk[209] = 0x14; /* d = 2^-10 */
    }
    return p;
}
static void gen_x(float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = (rnd() / 4294967296.0f) * 2.0f - 1.0f;
}

/* ---- scalar reference / variant ---- */
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
SCALAR static void dequant_block(const uint8_t *blk, float *y) {
    float d = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
    for (int i = 0; i < 256; i++) {
        int half = i / 128, within = i % 128;
        int lane = within % 32, quadrant = within / 32;
        uint8_t ql = (quadrant % 2 == 0) ? blk[64 * half + lane]
                                         : blk[64 * half + 32 + lane];
        int low = (quadrant < 2) ? (ql & 0x0f) : (ql >> 4);
        int high = (blk[128 + 32 * half + lane] >> (2 * quadrant)) & 3;
        int u = low | (high << 4);
        float sc = (float)(int8_t)blk[192 + i / 16];
        y[i] = (d * sc) * (float)(u - 32);
    }
}
SCALAR static void matvec_scalar(const uint8_t *w, int rows, int cols,
                                 const float *x, float *y) {
    int per_row = cols / 256;
    float tmp[256];
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            dequant_block(w + ((size_t)r * per_row + b) * BLK_BYTES, tmp);
            const float *xb = x + b * 256;
            for (int i = 0; i < 256; i++) acc += tmp[i] * xb[i];
        }
        y[r] = acc;
    }
}
static void matvec_ref64(const uint8_t *w, int rows, int cols,
                         const float *x, double *y) {
    int per_row = cols / 256;
    float tmp[256];
    for (int r = 0; r < rows; r++) {
        double acc = 0.0;
        for (int b = 0; b < per_row; b++) {
            dequant_block(w + ((size_t)r * per_row + b) * BLK_BYTES, tmp);
            for (int i = 0; i < 256; i++) acc += (double)tmp[i] * x[b * 256 + i];
        }
        y[r] = acc;
    }
}

/* ---- AVX2 unpack: u bytes for one (half, quadrant), 32 lanes ---- */
static inline __m256i unpack_u(const uint8_t *blk, int half, int quadrant) {
    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(blk + 64 * half));
    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(blk + 64 * half + 32));
    __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 128 + 32 * half));
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i mask30 = _mm256_set1_epi8(0x30);
    __m256i nib, hi;
    switch (quadrant) {
    case 0:
        nib = _mm256_and_si256(ql0, mask0f);
        hi = _mm256_and_si256(_mm256_slli_epi16(qh, 4), mask30);
        break;
    case 1:
        nib = _mm256_and_si256(ql1, mask0f);
        hi = _mm256_and_si256(_mm256_slli_epi16(qh, 2), mask30);
        break;
    case 2:
        nib = _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f);
        hi = _mm256_and_si256(qh, mask30);
        break;
    default:
        nib = _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f);
        hi = _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask30);
        break;
    }
    return _mm256_or_si256(nib, hi);
}

/* ---- f32 AVX2 ---- */
static void matvec_f32(const uint8_t *w, int rows, int cols,
                       const float *x, float *y) {
    int per_row = cols / 256;
    const __m256i c32 = _mm256_set1_epi32(32);
    for (int r = 0; r < rows; r++) {
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk = w + ((size_t)r * per_row + b) * BLK_BYTES;
            float d = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
            for (int half = 0; half < 2; half++)
                for (int q = 0; q < 4; q++) {
                    __m256i u = unpack_u(blk, half, q);
                    int j = 8 * half + 2 * q;
                    __m256 slo = _mm256_set1_ps(d * (float)(int8_t)blk[192 + j]);
                    __m256 shi = _mm256_set1_ps(d * (float)(int8_t)blk[192 + j + 1]);
                    const float *xb = x + b * 256 + 128 * half + 32 * q;
                    __m128i ulo = _mm256_castsi256_si128(u);
                    __m128i uhi = _mm256_extracti128_si256(u, 1);
                    __m128i chunk[4] = {ulo, _mm_srli_si128(ulo, 8),
                                        uhi, _mm_srli_si128(uhi, 8)};
                    for (int c = 0; c < 4; c++) {
                        __m256i e = _mm256_cvtepu8_epi32(chunk[c]);
                        __m256 wf = _mm256_cvtepi32_ps(
                            _mm256_sub_epi32(e, c32));
                        __m256 sc = (c < 2) ? slo : shi;
                        acc = _mm256_fmadd_ps(
                            _mm256_mul_ps(wf, sc),
                            _mm256_loadu_ps(xb + 8 * c), acc);
                    }
                }
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        y[r] = _mm_cvtss_f32(s);
    }
}

/* ---- i8 activation quantisation, per 256 block ---- */
typedef struct {
    int nblk;
    int8_t *qs;        /* nblk * 256 */
    float *dx;         /* nblk */
    __m256i *corr;     /* nblk * 8 quadrant correction vectors */
} ActQ;
static ActQ quant_act(const float *x, int cols) {
    ActQ a; a.nblk = cols / 256;
    a.qs = malloc(a.nblk * 256);
    a.dx = malloc(a.nblk * sizeof(float));
    a.corr = aligned_alloc(32, a.nblk * 8 * sizeof(__m256i));
    for (int b = 0; b < a.nblk; b++) {
        float mx = 0;
        for (int i = 0; i < 256; i++) mx = fmaxf(mx, fabsf(x[b * 256 + i]));
        float dx = mx / 127.0f;
        a.dx[b] = dx;
        int bsum[16] = {0};
        for (int i = 0; i < 256; i++) {
            int v = (int)lrintf(x[b * 256 + i] / dx);
            if (v > 127) v = 127; if (v < -127) v = -127;
            a.qs[b * 256 + i] = (int8_t)v;
            bsum[i / 16] += v;
        }
        for (int half = 0; half < 2; half++)
            for (int q = 0; q < 4; q++) {
                int j = 8 * half + 2 * q;
                a.corr[b * 8 + half * 4 + q] = _mm256_setr_epi32(
                    32 * bsum[j], 0, 0, 0, 32 * bsum[j + 1], 0, 0, 0);
            }
    }
    return a;
}

/* One quadrant i8 dot contribution into acc (8 f32 lanes = 4-elem
 * groups; lanes 0-3 scale slo, 4-7 shi). */
static inline __m256 quad_i8(__m256 acc, const uint8_t *blk, int half,
                             int q, const ActQ *a, int b) {
    __m256i u = unpack_u(blk, half, q);
    __m256i qs = _mm256_loadu_si256(
        (const __m256i *)(a->qs + b * 256 + 128 * half + 32 * q));
    __m256i p16 = _mm256_maddubs_epi16(u, qs);
    __m256i s32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    s32 = _mm256_sub_epi32(s32, a->corr[b * 8 + half * 4 + q]);
    int j = 8 * half + 2 * q;
    float d = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
    float base = d * a->dx[b];
    __m256 sc = _mm256_setr_ps(base * (float)(int8_t)blk[192 + j],
                               base * (float)(int8_t)blk[192 + j],
                               base * (float)(int8_t)blk[192 + j],
                               base * (float)(int8_t)blk[192 + j],
                               base * (float)(int8_t)blk[192 + j + 1],
                               base * (float)(int8_t)blk[192 + j + 1],
                               base * (float)(int8_t)blk[192 + j + 1],
                               base * (float)(int8_t)blk[192 + j + 1]);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), sc, acc);
}
static inline float hsum256(__m256 acc) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                          _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
static void matvec_i8(const uint8_t *w, int rows, int cols,
                      const ActQ *a, float *y) {
    int per_row = cols / 256;
    for (int r = 0; r < rows; r++) {
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk = w + ((size_t)r * per_row + b) * BLK_BYTES;
            for (int half = 0; half < 2; half++)
                for (int q = 0; q < 4; q++)
                    acc = quad_i8(acc, blk, half, q, a, b);
        }
        y[r] = hsum256(acc);
    }
}
/* v2: hoist d per block, scale vector via broadcasts+insert. */
static void matvec_i8_v2(const uint8_t *w, int rows, int cols,
                         const ActQ *a, float *y) {
    int per_row = cols / 256;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r++) {
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk = w + ((size_t)r * per_row + b) * BLK_BYTES;
            float base = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)))
                         * a->dx[b];
            for (int half = 0; half < 2; half++)
                for (int q = 0; q < 4; q++) {
                    __m256i u = unpack_u(blk, half, q);
                    __m256i qs = _mm256_loadu_si256((const __m256i *)
                        (a->qs + b * 256 + 128 * half + 32 * q));
                    __m256i s32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(u, qs), ones16);
                    s32 = _mm256_sub_epi32(
                        s32, a->corr[b * 8 + half * 4 + q]);
                    int j = 8 * half + 2 * q;
                    __m256 sc = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(
                            base * (float)(int8_t)blk[192 + j])),
                        _mm_set1_ps(base * (float)(int8_t)blk[192 + j + 1]),
                        1);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), sc, acc);
                }
        }
        y[r] = hsum256(acc);
    }
}
/* Fused gate+up: same shape, shared activation, row-interleaved. */
static void matvec_i8_fused(const uint8_t *wg, const uint8_t *wu,
                            int rows, int cols, const ActQ *a,
                            float *yg, float *yu) {
    int per_row = cols / 256;
    for (int r = 0; r < rows; r++) {
        __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
        for (int b = 0; b < per_row; b++) {
            const uint8_t *bg = wg + ((size_t)r * per_row + b) * BLK_BYTES;
            const uint8_t *bu = wu + ((size_t)r * per_row + b) * BLK_BYTES;
            for (int half = 0; half < 2; half++)
                for (int q = 0; q < 4; q++) {
                    ag = quad_i8(ag, bg, half, q, a, b);
                    au = quad_i8(au, bu, half, q, a, b);
                }
        }
        yg[r] = hsum256(ag); yu[r] = hsum256(au);
    }
}
/* Batch B=8 tokens, one expert tensor: unpack once per quadrant. */
static void matvec_i8_batch8(const uint8_t *w, int rows, int cols,
                             const ActQ a[8], float *y /* [8][rows] */) {
    int per_row = cols / 256;
    for (int r = 0; r < rows; r++) {
        __m256 acc[8];
        for (int t = 0; t < 8; t++) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk = w + ((size_t)r * per_row + b) * BLK_BYTES;
            float d = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
            for (int half = 0; half < 2; half++)
                for (int q = 0; q < 4; q++) {
                    __m256i u = unpack_u(blk, half, q);
                    int j = 8 * half + 2 * q;
                    float slo = (float)(int8_t)blk[192 + j];
                    float shi = (float)(int8_t)blk[192 + j + 1];
                    for (int t = 0; t < 8; t++) {
                        __m256i qs = _mm256_loadu_si256((const __m256i *)
                            (a[t].qs + b * 256 + 128 * half + 32 * q));
                        __m256i p16 = _mm256_maddubs_epi16(u, qs);
                        __m256i s32 = _mm256_madd_epi16(
                            p16, _mm256_set1_epi16(1));
                        s32 = _mm256_sub_epi32(
                            s32, a[t].corr[b * 8 + half * 4 + q]);
                        float base = d * a[t].dx[b];
                        __m256 sc = _mm256_setr_ps(
                            base * slo, base * slo, base * slo, base * slo,
                            base * shi, base * shi, base * shi, base * shi);
                        acc[t] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(s32), sc, acc[t]);
                    }
                }
        }
        for (int t = 0; t < 8; t++) y[t * rows + r] = hsum256(acc[t]);
    }
}

/* ---- bench harness ---- */
typedef struct { const uint8_t *gate, *up, *down; } Expert;
static Expert ex[KEXP];
static float *x_h, *x_m, *ybuf, *ybuf2, *y8;
static ActQ act_h, act_m, act8[8];
static double sink = 0;

enum { W_SCALAR_RES, W_SCALAR_STREAM, W_F32_RES, W_F32_STREAM,
       W_I8_RES, W_I8_STREAM, W_I8_DOWN_RES, W_I8_DOWN_STREAM,
       W_I8_PAIR_STREAM, W_I8_FUSED_STREAM, W_I8_EXPERT_STREAM,
       W_I8_BATCH8_RES, W_I8V2_RES, W_I8V2_STREAM, W_N };
static const char *wname[W_N] = {
    "scalar_gate_res", "scalar_gate_stream", "f32_gate_res",
    "f32_gate_stream", "i8_gate_res", "i8_gate_stream",
    "i8_down_res", "i8_down_stream", "i8_pair_stream",
    "i8_fused_stream", "i8_expert_stream", "i8_batch8_res", "i8v2_gate_res",
    "i8v2_gate_stream"};
/* elements per rep and reps per round (aim ~30-80 ms/workload) */
static const double welem[W_N] = {
    M*H, M*H, M*H, M*H, M*H, M*H, H*M, H*M, 2.0*M*H, 2.0*M*H,
    3.0*M*H, 8.0*M*H, M*H, M*H};
static const int wreps[W_N] = {2, 2, 8, 8, 48, 48, 48, 48,
                               24, 24, 16, 8, 48, 48};

static void run_workload(int w, int reps) {
    for (int i = 0; i < reps; i++) {
        const Expert *e = &ex[i % KEXP];
        switch (w) {
        case W_SCALAR_RES: matvec_scalar(ex[0].gate, M, H, x_h, ybuf); break;
        case W_SCALAR_STREAM: matvec_scalar(e->gate, M, H, x_h, ybuf); break;
        case W_F32_RES: matvec_f32(ex[0].gate, M, H, x_h, ybuf); break;
        case W_F32_STREAM: matvec_f32(e->gate, M, H, x_h, ybuf); break;
        case W_I8_RES: matvec_i8(ex[0].gate, M, H, &act_h, ybuf); break;
        case W_I8_STREAM: matvec_i8(e->gate, M, H, &act_h, ybuf); break;
        case W_I8_DOWN_RES: matvec_i8(ex[0].down, H, M, &act_m, ybuf); break;
        case W_I8_DOWN_STREAM: matvec_i8(e->down, H, M, &act_m, ybuf); break;
        case W_I8_PAIR_STREAM:
            matvec_i8(e->gate, M, H, &act_h, ybuf);
            matvec_i8(e->up, M, H, &act_h, ybuf2); break;
        case W_I8_FUSED_STREAM:
            matvec_i8_fused(e->gate, e->up, M, H, &act_h, ybuf, ybuf2);
            break;
        case W_I8_EXPERT_STREAM:
            matvec_i8(e->gate, M, H, &act_h, ybuf);
            matvec_i8(e->up, M, H, &act_h, ybuf2);
            matvec_i8(e->down, H, M, &act_m, ybuf); break;
        case W_I8_BATCH8_RES:
            matvec_i8_batch8(ex[0].gate, M, H, act8, y8); break;
        case W_I8V2_RES: matvec_i8_v2(ex[0].gate, M, H, &act_h, ybuf); break;
        case W_I8V2_STREAM: matvec_i8_v2(e->gate, M, H, &act_h, ybuf); break;
        }
        sink += ybuf[0] + ybuf[M - 1];
    }
}
static int cmp_double(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return v[n / 2];
}

int main(void) {
    for (int i = 0; i < KEXP; i++) {
        ex[i].gate = gen_tensor(M, H);
        ex[i].up = gen_tensor(M, H);
        ex[i].down = gen_tensor(H, M);
    }
    x_h = malloc(H * 4); x_m = malloc(M * 4);
    ybuf = malloc(H * 4); ybuf2 = malloc(H * 4); y8 = malloc(8 * M * 4);
    gen_x(x_h, H); gen_x(x_m, M);
    act_h = quant_act(x_h, H); act_m = quant_act(x_m, M);
    float *xt = malloc(H * 4);
    for (int t = 0; t < 8; t++) {
        if (t == 0) act8[t] = act_h;
        else { gen_x(xt, H); act8[t] = quant_act(xt, H); }
    }

    /* correctness vs f64 reference, gate tensor expert 0 */
    double *yref = malloc(M * sizeof(double));
    matvec_ref64(ex[0].gate, M, H, x_h, yref);
    float *ys = malloc(M * 4), *yf = malloc(M * 4), *yi = malloc(M * 4);
    matvec_scalar(ex[0].gate, M, H, x_h, ys);
    matvec_f32(ex[0].gate, M, H, x_h, yf);
    matvec_i8(ex[0].gate, M, H, &act_h, yi);
    double es = 0, ef = 0, num = 0, den = 0, dot = 0, ny = 0, nr = 0;
    for (int r = 0; r < M; r++) {
        es = fmax(es, fabs(ys[r] - yref[r]));
        ef = fmax(ef, fabs(yf[r] - yref[r]));
        num += (yi[r] - yref[r]) * (yi[r] - yref[r]);
        den += yref[r] * yref[r];
        dot += yi[r] * yref[r]; ny += (double)yi[r] * yi[r];
        nr += yref[r] * yref[r];
    }
    printf("correct gate 768x2048: scalar maxabs=%.3e f32avx2 maxabs=%.3e "
           "i8 rmsrel=%.3e cosine=%.8f max|yref|=%.3f\n",
           es, ef, sqrt(num / den), dot / sqrt(ny * nr),
           sqrt(nr / M) * 3);
    /* fused == separate, batch8 token0 == single (bitwise) */
    float *yg = malloc(M * 4), *yu = malloc(M * 4), *yu2 = malloc(M * 4);
    matvec_i8(ex[0].up, M, H, &act_h, yu2);
    matvec_i8_fused(ex[0].gate, ex[0].up, M, H, &act_h, yg, yu);
    matvec_i8_batch8(ex[0].gate, M, H, act8, y8);
    float *yv2 = malloc(M * 4);
    matvec_i8_v2(ex[0].gate, M, H, &act_h, yv2);
    printf("i8v2 vs i8 bitwise=%d\n", memcmp(yv2, yi, M * 4) == 0);
    printf("fused vs separate bitwise: gate=%d up=%d; batch8 t0 vs i8 "
           "bitwise=%d\n",
           memcmp(yg, yi, M * 4) == 0, memcmp(yu, yu2, M * 4) == 0,
           memcmp(y8, yi, M * 4) == 0);
    /* down correctness spot check */
    double *ydref = malloc(H * sizeof(double));
    float *ydi = malloc(H * 4);
    matvec_ref64(ex[0].down, H, M, x_m, ydref);
    matvec_i8(ex[0].down, H, M, &act_m, ydi);
    num = den = 0;
    for (int r = 0; r < H; r++) {
        num += (ydi[r] - ydref[r]) * (ydi[r] - ydref[r]);
        den += ydref[r] * ydref[r];
    }
    printf("correct down 2048x768: i8 rmsrel=%.3e\n", sqrt(num / den));

    /* bench: interleaved rounds, rotate order */
    const int ROUNDS = 25;
    double rate[W_N][25];
    for (int w = 0; w < W_N; w++) run_workload(w, 2); /* warm */
    for (int rd = 0; rd < ROUNDS; rd++) {
        int order[W_N];
        for (int k = 0; k < W_N; k++) order[k] = k;
        for (int k = W_N - 1; k > 0; k--) { /* seeded shuffle */
            int j = rnd() % (k + 1);
            int t = order[k]; order[k] = order[j]; order[j] = t;
        }
        for (int k = 0; k < W_N; k++) {
            int w = order[k];
            double t0 = now_s();
            run_workload(w, wreps[w]);
            double dt = now_s() - t0;
            rate[w][rd] = welem[w] * wreps[w] / dt / 1e9; /* Gelem/s */
        }
    }
    printf("\n%-20s %10s %10s %10s  (%d shuffled interleaved rounds; "
           "best = least-contended round)\n",
           "workload", "med Gelem/s", "best Gelem/s", "best GB/s", ROUNDS);
    double med[W_N], best[W_N];
    for (int w = 0; w < W_N; w++) {
        double tmp[25]; memcpy(tmp, rate[w], sizeof tmp);
        med[w] = median(tmp, ROUNDS);
        best[w] = tmp[ROUNDS - 1]; /* median() sorted tmp */
        printf("%-20s %10.3f %10.3f %10.3f\n", wname[w], med[w], best[w],
               best[w] * (BLK_BYTES / 256.0));
    }
    /* paired per-round ratios */
    struct { const char *name; int a, b; } pairs[] = {
        {"f32_res/scalar_res", W_F32_RES, W_SCALAR_RES},
        {"i8_res/scalar_res", W_I8_RES, W_SCALAR_RES},
        {"i8_stream/i8_res", W_I8_STREAM, W_I8_RES},
        {"scalar_stream/scalar_res", W_SCALAR_STREAM, W_SCALAR_RES},
        {"f32_stream/f32_res", W_F32_STREAM, W_F32_RES},
        {"i8_down_res/i8_gate_res", W_I8_DOWN_RES, W_I8_RES},
        {"i8_down_stream/i8_gate_stream", W_I8_DOWN_STREAM, W_I8_STREAM},
        {"fused/pair_separate_stream", W_I8_FUSED_STREAM, W_I8_PAIR_STREAM},
        {"batch8_per_token/i8_res", W_I8_BATCH8_RES, W_I8_RES},
        {"i8v2_res/i8_res", W_I8V2_RES, W_I8_RES},
        {"i8v2_stream/i8v2_res", W_I8V2_STREAM, W_I8V2_RES},
    };
    printf("\npaired ratios (median of per-round ratios):\n");
    for (size_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]); p++) {
        double rr[25];
        for (int rd = 0; rd < ROUNDS; rd++)
            rr[rd] = rate[pairs[p].a][rd] / rate[pairs[p].b][rd];
        printf("%-34s %.3f\n", pairs[p].name, median(rr, ROUNDS));
    }
    double expert_gbs = best[W_I8_EXPERT_STREAM] * (BLK_BYTES / 256.0);
    printf("\nscenario A Q6 expert-only ceiling [VM t1, best round]: "
           "%.3f GB/s / 1.486 GB/token = %.2f tok/s (ggml-rate 9.3, "
           "scalar best %.2f)\n",
           expert_gbs, expert_gbs / 1.486,
           best[W_SCALAR_STREAM] * (BLK_BYTES / 256.0) / 1.486);
    printf("sink=%.6f\n", sink);
    return 0;
}
