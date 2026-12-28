/* s540 MoE expert matvec Q4_K probe. See README.md (hypotheses first).
 * Synthetic deterministic Q4_K experts, h=2048 m=768 (s443 scenario A).
 * A = scalar f32 dequant, B = AVX2 integer (Q8 act + maddubs, no VNNI),
 * B-scalar = integer reference for bit-exactness. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define H 2048
#define M 768
#define QK 256
#define BLK 144
#define GATE_BYTES ((size_t)M * (H / QK) * BLK)   /* 884736 */
#define DOWN_BYTES ((size_t)H * (M / QK) * BLK)   /* 884736 */
#define EXPERT_BYTES (2 * GATE_BYTES + DOWN_BYTES)
#define EXPERT_ELEM (3.0 * H * M)
#define SCALAR __attribute__((optimize("no-tree-vectorize")))

typedef struct { uint8_t *gate, *up, *down; } Expert;

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, frac = h & 0x3ffu, bits;
    if (exp == 0) bits = sign | (frac << 13); /* gen never emits subnormal */
    else bits = sign | ((exp + 112u) << 23) | (frac << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint16_t load_u16(const uint8_t *p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}
static void scale_min(const uint8_t *pk, int j, int *sc, int *mn) {
    if (j < 4) { *sc = pk[j] & 63; *mn = pk[j + 4] & 63; }
    else {
        *sc = (pk[j + 4] & 0x0f) | ((pk[j - 4] >> 6) << 4);
        *mn = (pk[j + 4] >> 4) | ((pk[j] >> 6) << 4);
    }
}
/* Q4_K u at element i: chunk i/64, byte lane i%32, low nibble first half */
static int u_at(const uint8_t *blk, int i) {
    uint8_t byte = blk[16 + 32 * (i / 64) + (i % 32)];
    return (i % 64 < 32) ? (byte & 0x0f) : (byte >> 4);
}

/* Realistic-ish blocks: d=2^-11, dmin=2^-8, sc in 4..40 and
 * mn ~= 0.9375*sc so E[w] ~= 0 (d*sc*E[u]=d*sc*7.5 ~= dmin*mn),
 * w std ~0.046. First run used independent full-range sc/mn:
 * biased w, expert rel RMS 4% from silu saturation, not kernel
 * numerics (run1-biased-gen.txt). Pack scales/mins per ggml layout. */
static void gen_blocks(uint8_t *w, size_t bytes) {
    for (size_t off = 0; off < bytes; off += BLK) {
        uint8_t *blk = w + off;
        uint16_t d = 0x1000, dm = 0x1c00;
        memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
        int sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            sc[j] = 4 + (int)(rnd() % 37);
            mn[j] = (int)lrint(0.9375 * sc[j]) + (int)(rnd() % 5) - 2;
            if (mn[j] < 0) mn[j] = 0; if (mn[j] > 63) mn[j] = 63;
        }
        uint8_t *pk = blk + 4;
        memset(pk, 0, 12);
        for (int j = 0; j < 4; j++) {
            pk[j] = (uint8_t)((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
            pk[j + 4] = (uint8_t)((mn[j] & 63) | ((mn[j + 4] >> 4) << 6));
            pk[j + 8] = (uint8_t)((sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4));
        }
        for (int i = 16; i < BLK; i++) blk[i] = (uint8_t)rnd();
    }
}
static void gen_x(float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = ((float)(rnd() >> 40) / 16777216.0f) * 2.0f - 1.0f;
}

/* ---- A: scalar f32 dequant matvec ---- */
SCALAR static void matvec_f32(const uint8_t *w, const float *x, float *y,
                              int rows, int cols) {
    int per = cols / QK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per; b++) {
            const uint8_t *blk = w + ((size_t)r * per + b) * BLK;
            const float *xb = x + b * QK;
            float d = f16_to_f32(load_u16(blk));
            float dmin = f16_to_f32(load_u16(blk + 2));
            for (int j = 0; j < 8; j++) {
                int sc, mn; scale_min(blk + 4, j, &sc, &mn);
                float d1 = d * (float)sc, m1 = dmin * (float)mn;
                for (int lane = 0; lane < 32; lane++) {
                    int i = 32 * j + lane;
                    acc += (d1 * (float)u_at(blk, i) - m1) * xb[i];
                }
            }
        }
        y[r] = acc;
    }
}

/* ---- activation quant (Q8_K style) ---- */
SCALAR static void quant_act(const float *x, int8_t *q, float *d_q8,
                             int32_t *sub_sums, int cols) {
    int nb = cols / QK;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * QK;
        float amax = 0.0f;
        for (int i = 0; i < QK; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = (d == 0.0f) ? 0.0f : 1.0f / d;
        d_q8[b] = d;
        for (int j = 0; j < 8; j++) {
            int32_t sum = 0;
            for (int lane = 0; lane < 32; lane++) {
                int i = 32 * j + lane;
                int v = (int)lrintf(xb[i] * id);
                if (v > 127) v = 127; if (v < -127) v = -127;
                q[b * QK + i] = (int8_t)v; sum += v;
            }
            sub_sums[b * 8 + j] = sum;
        }
    }
}

SCALAR static int32_t block_s_scalar(const uint8_t *blk, const int8_t *q) {
    int32_t s = 0;
    for (int j = 0; j < 8; j++) {
        int sc, mn; scale_min(blk + 4, j, &sc, &mn);
        int32_t dot = 0;
        for (int lane = 0; lane < 32; lane++)
            dot += u_at(blk, 32 * j + lane) * (int32_t)q[32 * j + lane];
        s += sc * dot;
    }
    return s;
}

__attribute__((target("avx2")))
static int32_t block_s_avx2(const uint8_t *blk, const int8_t *q) {
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    int32_t s = 0;
    for (int c = 0; c < 4; c++) {
        __m256i qs = _mm256_loadu_si256((const __m256i *)(blk + 16 + 32 * c));
        __m256i u_lo = _mm256_and_si256(qs, mask0f);                    /* sub 2c */
        __m256i u_hi = _mm256_and_si256(_mm256_srli_epi16(qs, 4), mask0f); /* 2c+1 */
        for (int half = 0; half < 2; half++) {
            int j = 2 * c + half, sc, mn;
            scale_min(blk + 4, j, &sc, &mn);
            __m256i u = half ? u_hi : u_lo;
            __m256i qv = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
            /* |pair| <= 2*15*127 = 3810, no i16 saturation */
            __m256i pairs = _mm256_maddubs_epi16(u, qv);
            __m256i dot8 = _mm256_madd_epi16(pairs, ones16);
            __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(dot8),
                                         _mm256_extracti128_si256(dot8, 1));
            sum4 = _mm_hadd_epi32(sum4, sum4);
            sum4 = _mm_hadd_epi32(sum4, sum4);
            s += sc * _mm_cvtsi128_si32(sum4);
        }
    }
    return s;
}

static void matvec_int(const uint8_t *w, const int8_t *q, const float *d_q8,
                       const int32_t *sub_sums, float *y, int rows, int cols,
                       int use_avx2) {
    int per = cols / QK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per; b++) {
            const uint8_t *blk = w + ((size_t)r * per + b) * BLK;
            float d = f16_to_f32(load_u16(blk));
            float dmin = f16_to_f32(load_u16(blk + 2));
            int32_t s = use_avx2 ? block_s_avx2(blk, q + b * QK)
                                 : block_s_scalar(blk, q + b * QK);
            int32_t msum = 0;
            for (int j = 0; j < 8; j++) {
                int sc, mn; scale_min(blk + 4, j, &sc, &mn);
                msum += mn * sub_sums[b * 8 + j];
            }
            acc += d_q8[b] * (d * (float)s - dmin * (float)msum);
        }
        y[r] = acc;
    }
}

/* ---- full expert SwiGLU ---- */
static float gate_buf[M], up_buf[M], act_buf[M];
static int8_t q_buf[H]; static float dq_buf[H / QK]; static int32_t ss_buf[H / QK * 8];

static void expert_f32(const Expert *e, const float *x, float *y) {
    matvec_f32(e->gate, x, gate_buf, M, H);
    matvec_f32(e->up, x, up_buf, M, H);
    for (int i = 0; i < M; i++)
        act_buf[i] = (gate_buf[i] / (1.0f + expf(-gate_buf[i]))) * up_buf[i];
    matvec_f32(e->down, act_buf, y, H, M);
}
static void expert_int(const Expert *e, const float *x, float *y, int use_avx2) {
    quant_act(x, q_buf, dq_buf, ss_buf, H);          /* once for gate+up */
    matvec_int(e->gate, q_buf, dq_buf, ss_buf, gate_buf, M, H, use_avx2);
    matvec_int(e->up, q_buf, dq_buf, ss_buf, up_buf, M, H, use_avx2);
    for (int i = 0; i < M; i++)
        act_buf[i] = (gate_buf[i] / (1.0f + expf(-gate_buf[i]))) * up_buf[i];
    quant_act(act_buf, q_buf, dq_buf, ss_buf, M);    /* per-expert, cannot share */
    matvec_int(e->down, q_buf, dq_buf, ss_buf, y, H, M, use_avx2);
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static Expert experts[8];
static float x_buf[H], y_buf[H];
static double sink = 0.0;

/* paired bench: fn_a/fn_b run `reps` units; returns via prints */
typedef void (*RunFn)(int reps);
static void paired(const char *name, double elem_per_unit,
                   RunFn fa, int reps_a, RunFn fb, int reps_b, int rounds) {
    double ta[16], tb[16], ratio[16];
    fa(1); fb(1); /* warm */
    for (int r = 0; r < rounds; r++) {
        double t0, t1, t2;
        if (r % 2 == 0) {
            t0 = now_s(); fa(reps_a); t1 = now_s(); fb(reps_b); t2 = now_s();
            ta[r] = (t1 - t0) / reps_a; tb[r] = (t2 - t1) / reps_b;
        } else {
            t0 = now_s(); fb(reps_b); t1 = now_s(); fa(reps_a); t2 = now_s();
            tb[r] = (t1 - t0) / reps_b; ta[r] = (t2 - t1) / reps_a;
        }
        ratio[r] = ta[r] / tb[r];
        printf("%s round %d A %.4f ms B %.4f ms ratio %.3f\n", name, r,
               ta[r] * 1e3, tb[r] * 1e3, ratio[r]);
    }
    double mina = ta[0], minb = tb[0];
    for (int r = 1; r < rounds; r++) {
        if (ta[r] < mina) mina = ta[r];
        if (tb[r] < minb) minb = tb[r];
    }
    printf("%s MIN A %.4f ms %.3f Gelem/s | B %.4f ms %.3f Gelem/s | min ratio %.3f\n",
           name, mina * 1e3, elem_per_unit / mina / 1e9,
           minb * 1e3, elem_per_unit / minb / 1e9, mina / minb);
    double ma = median(ta, rounds), mb = median(tb, rounds);
    double mr = median(ratio, rounds);
    printf("%s MEDIAN A %.4f ms %.3f Gelem/s | B %.4f ms %.3f Gelem/s %.3f GB/s | paired ratio %.3f\n",
           name, ma * 1e3, elem_per_unit / ma / 1e9,
           mb * 1e3, elem_per_unit / mb / 1e9,
           elem_per_unit * (144.0 / 256.0) / mb / 1e9, mr);
}

static void run_gate_a(int reps) {
    for (int i = 0; i < reps; i++) { matvec_f32(experts[0].gate, x_buf, y_buf, M, H); sink += y_buf[0] + y_buf[M - 1]; }
}
static void run_gate_b(int reps) {
    quant_act(x_buf, q_buf, dq_buf, ss_buf, H);
    for (int i = 0; i < reps; i++) { matvec_int(experts[0].gate, q_buf, dq_buf, ss_buf, y_buf, M, H, 1); sink += y_buf[0] + y_buf[M - 1]; }
}
static void run_down_a(int reps) {
    for (int i = 0; i < reps; i++) { matvec_f32(experts[0].down, x_buf, y_buf, H, M); sink += y_buf[0] + y_buf[H - 1]; }
}
static void run_down_b(int reps) {
    quant_act(x_buf, q_buf, dq_buf, ss_buf, M);
    for (int i = 0; i < reps; i++) { matvec_int(experts[0].down, q_buf, dq_buf, ss_buf, y_buf, H, M, 1); sink += y_buf[0] + y_buf[H - 1]; }
}
static void run_expert_a(int reps) {
    for (int i = 0; i < reps; i++) { expert_f32(&experts[0], x_buf, y_buf); sink += y_buf[0] + y_buf[H - 1]; }
}
static void run_expert_b(int reps) {
    for (int i = 0; i < reps; i++) { expert_int(&experts[0], x_buf, y_buf, 1); sink += y_buf[0] + y_buf[H - 1]; }
}
/* streaming: one unit = 8 distinct experts (k=8 routed set) */
static void run_stream_a(int reps) {
    for (int i = 0; i < reps; i++)
        for (int e = 0; e < 8; e++) { expert_f32(&experts[e], x_buf, y_buf); sink += y_buf[0]; }
}
static void run_stream_b(int reps) {
    for (int i = 0; i < reps; i++)
        for (int e = 0; e < 8; e++) { expert_int(&experts[e], x_buf, y_buf, 1); sink += y_buf[0]; }
}

int main(int argc, char **argv) {
    if (!__builtin_cpu_supports("avx2")) { printf("NO AVX2\n"); return 2; }
    for (int e = 0; e < 8; e++) {
        experts[e].gate = malloc(GATE_BYTES);
        experts[e].up = malloc(GATE_BYTES);
        experts[e].down = malloc(DOWN_BYTES);
        gen_blocks(experts[e].gate, GATE_BYTES);
        gen_blocks(experts[e].up, GATE_BYTES);
        gen_blocks(experts[e].down, DOWN_BYTES);
    }
    gen_x(x_buf, H);
    printf("expert_bytes %zu elem %.0f\n", (size_t)EXPERT_BYTES, EXPERT_ELEM);

    if (argc > 1 && strcmp(argv[1], "dump") == 0) {
        /* row-0 gate blocks + x bits for Python f64 oracle */
        printf("gate_row0_hex ");
        for (size_t i = 0; i < (size_t)(H / QK) * BLK; i++)
            printf("%02x", experts[0].gate[i]);
        printf("\nx_bits ");
        for (int i = 0; i < H; i++) { uint32_t b; memcpy(&b, &x_buf[i], 4); printf("%08x", b); }
        float y1[M]; matvec_f32(experts[0].gate, x_buf, y1, M, H);
        printf("\ngate_y0 %.9g\n", y1[0]);
        return 0;
    }

    /* ---- correctness ---- */
    static float ya[H], yb[H], ys[H];
    struct { const char *name; const uint8_t *w; int rows, cols; } shapes[3] = {
        {"gate", experts[0].gate, M, H},
        {"up", experts[0].up, M, H},
        {"down", experts[0].down, H, M},
    };
    for (int s = 0; s < 3; s++) {
        matvec_f32(shapes[s].w, x_buf, ya, shapes[s].rows, shapes[s].cols);
        quant_act(x_buf, q_buf, dq_buf, ss_buf, shapes[s].cols);
        matvec_int(shapes[s].w, q_buf, dq_buf, ss_buf, yb, shapes[s].rows, shapes[s].cols, 1);
        matvec_int(shapes[s].w, q_buf, dq_buf, ss_buf, ys, shapes[s].rows, shapes[s].cols, 0);
        int bitdiff = 0; double num = 0, den = 0;
        for (int i = 0; i < shapes[s].rows; i++) {
            if (memcmp(&yb[i], &ys[i], 4) != 0) bitdiff++;
            double d = (double)yb[i] - ya[i]; num += d * d; den += (double)ya[i] * ya[i];
        }
        printf("check %s avx2_vs_scalarint bitdiff %d/%d rel_rms_vs_f32 %.6f\n",
               shapes[s].name, bitdiff, shapes[s].rows, sqrt(num / den));
    }
    expert_f32(&experts[0], x_buf, ya);
    expert_int(&experts[0], x_buf, yb, 1);
    expert_int(&experts[0], x_buf, ys, 0);
    int bitdiff = 0; double num = 0, den = 0;
    for (int i = 0; i < H; i++) {
        if (memcmp(&yb[i], &ys[i], 4) != 0) bitdiff++;
        double d = (double)yb[i] - ya[i]; num += d * d; den += (double)ya[i] * ya[i];
    }
    printf("check expert avx2_vs_scalarint bitdiff %d/%d rel_rms_vs_f32 %.6f ysum %.6f\n",
           bitdiff, H, sqrt(num / den), yb[0] + yb[H - 1]);

    /* ---- quant cost ---- */
    for (int cols_i = 0; cols_i < 2; cols_i++) {
        int cols = cols_i ? M : H;
        double t[7];
        for (int r = 0; r < 7; r++) {
            double t0 = now_s();
            for (int i = 0; i < 2000; i++) quant_act(x_buf, q_buf, dq_buf, ss_buf, cols);
            t[r] = (now_s() - t0) / 2000;
            sink += q_buf[0] + dq_buf[0];
        }
        printf("quant cols %d median %.3f us\n", cols, median(t, 7) * 1e6);
    }

    /* ---- paired benches [VM t1] ---- */
    paired("gate_warm", (double)M * H, run_gate_a, 8, run_gate_b, 64, 7);
    paired("down_warm", (double)H * M, run_down_a, 8, run_down_b, 64, 7);
    paired("expert_warm", EXPERT_ELEM, run_expert_a, 4, run_expert_b, 32, 7);
    paired("expert_stream8", 8 * EXPERT_ELEM, run_stream_a, 1, run_stream_b, 4, 5);
    printf("sink %.6f\n", sink);
    return 0;
}
