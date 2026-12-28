// s494 qk-norm+rope+kv v2 exact probe. Foreign-C AVX-512 model
// of engine-v19-kvauto qk_norm_rope_kv (d=128, nq=16, nkv=8,
// f32 KV). -ffp-contract=off mirrors engine no-FMA. Scalar ss
// per head is never reassociated; variants only reschedule
// independent heads/chunks. See README hypotheses (pre-run).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NQ 16
#define NKV 8
#define D 128
#define HALF 64
#define CAP 256
#define EPS 1e-6f

typedef float *restrict rp;
typedef const float *restrict crp;

static inline __m512 ld(crp p) { return _mm512_loadu_ps(p); }
static inline void st(rp p, __m512 x) { _mm512_storeu_ps(p, x); }

// one chunk (16 lanes) of norm+rope for a head; dst may be q
// in place or kcache. Identical ops in every variant.
static inline void apply_chunk(const float *x, float *dst, crp w, crp cs, crp sn,
                               int c, __m512 inv) {
    __m512 a = ld(x + c), b = ld(x + HALF + c);
    __m512 an = _mm512_mul_ps(_mm512_mul_ps(a, ld(w + c)), inv);
    __m512 bn = _mm512_mul_ps(_mm512_mul_ps(b, ld(w + HALF + c)), inv);
    __m512 cv = ld(cs + c), sv = ld(sn + c);
    st(dst + c, _mm512_sub_ps(_mm512_mul_ps(an, cv), _mm512_mul_ps(bn, sv)));
    st(dst + HALF + c,
       _mm512_add_ps(_mm512_mul_ps(bn, cv), _mm512_mul_ps(an, sv)));
}
static inline void apply_chunk_pre(const float *x, float *dst, __m512 wa, __m512 wb,
                                   __m512 cv, __m512 sv, int c, __m512 inv) {
    __m512 a = ld(x + c), b = ld(x + HALF + c);
    __m512 an = _mm512_mul_ps(_mm512_mul_ps(a, wa), inv);
    __m512 bn = _mm512_mul_ps(_mm512_mul_ps(b, wb), inv);
    st(dst + c, _mm512_sub_ps(_mm512_mul_ps(an, cv), _mm512_mul_ps(bn, sv)));
    st(dst + HALF + c,
       _mm512_add_ps(_mm512_mul_ps(bn, cv), _mm512_mul_ps(an, sv)));
}
static inline float inv_of(float ss) {
    return 1.0f / sqrtf(ss / (float)D + EPS);
}
static inline float ss_head(crp x) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    return ss;
}

// ---- cur: faithful shipped form ----
static void var_cur(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                    rp kc, rp vc, int pos) {
    for (int j = 0; j < NQ; j++) {
        __m512 inv = _mm512_set1_ps(inv_of(ss_head(q + j * D)));
        for (int c = 0; c < HALF; c += 16)
            apply_chunk(q + j * D, q + j * D, qn, cs, sn, c, inv);
    }
    for (int j = 0; j < NKV; j++) {
        __m512 inv = _mm512_set1_ps(inv_of(ss_head(k + j * D)));
        rp kd = kc + ((size_t)j * CAP + pos) * D;
        rp vd = vc + ((size_t)j * CAP + pos) * D;
        for (int c = 0; c < HALF; c += 16) {
            apply_chunk(k + j * D, kd, kn, cs, sn, c, inv);
            st(vd + c, ld(v + j * D + c));
            st(vd + HALF + c, ld(v + j * D + HALF + c));
        }
    }
}

// ---- ssG: interleave G independent ss chains ----
static inline __attribute__((always_inline)) void
ss_group(crp x, int j0, int G, float *inv_out) {
    float ss[16] = {0};
    for (int i = 0; i < D; i++)
        for (int g = 0; g < G; g++) {
            float t = x[(j0 + g) * D + i];
            ss[g] += t * t;
        }
    for (int g = 0; g < G; g++) inv_out[g] = inv_of(ss[g]);
}
static inline __attribute__((always_inline)) void
var_ss(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn, rp kc, rp vc,
       int pos, int G) {
    for (int j = 0; j < NQ; j += G) {
        float invs[16];
        ss_group(q, j, G, invs);
        for (int g = 0; g < G; g++) {
            __m512 inv = _mm512_set1_ps(invs[g]);
            for (int c = 0; c < HALF; c += 16)
                apply_chunk(q + (j + g) * D, q + (j + g) * D, qn, cs, sn, c,
                            inv);
        }
    }
    int GK = G < NKV ? G : NKV;
    for (int j = 0; j < NKV; j += GK) {
        float invs[16];
        ss_group(k, j, GK, invs);
        for (int g = 0; g < GK; g++) {
            __m512 inv = _mm512_set1_ps(invs[g]);
            rp kd = kc + ((size_t)(j + g) * CAP + pos) * D;
            rp vd = vc + ((size_t)(j + g) * CAP + pos) * D;
            for (int c = 0; c < HALF; c += 16) {
                apply_chunk(k + (j + g) * D, kd, kn, cs, sn, c, inv);
                st(vd + c, ld(v + (j + g) * D + c));
                st(vd + HALF + c, ld(v + (j + g) * D + HALF + c));
            }
        }
    }
}
static void var_ss2(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                    rp kc, rp vc, int pos) {
    var_ss(q, k, v, qn, kn, cs, sn, kc, vc, pos, 2);
}
static void var_ss4(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                    rp kc, rp vc, int pos) {
    var_ss(q, k, v, qn, kn, cs, sn, kc, vc, pos, 4);
}
static void var_ss8(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                    rp kc, rp vc, int pos) {
    var_ss(q, k, v, qn, kn, cs, sn, kc, vc, pos, 8);
}

// exploratory, added post-run2 (not pre-registered): ss16 Q / ss8 K
static void var_ss16(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                     rp kc, rp vc, int pos) {
    var_ss(q, k, v, qn, kn, cs, sn, kc, vc, pos, 16);
}

// ---- chunkouter / v2: inv precompute, chunk-outer apply ----
static inline __attribute__((always_inline)) void
var_chunk(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn, rp kc, rp vc,
          int pos, int G) { // G=1 serial ss, G=4 ss-interleaved
    float invq[NQ], invk[NKV];
    for (int j = 0; j < NQ; j += G) ss_group(q, j, G, invq + j);
    for (int j = 0; j < NKV; j += (G < NKV ? G : NKV))
        ss_group(k, j, G < NKV ? G : NKV, invk + j);
    for (int c = 0; c < HALF; c += 16) {
        __m512 wa = ld(qn + c), wb = ld(qn + HALF + c);
        __m512 cv = ld(cs + c), sv = ld(sn + c);
        for (int j = 0; j < NQ; j++)
            apply_chunk_pre(q + j * D, q + j * D, wa, wb, cv, sv, c,
                            _mm512_set1_ps(invq[j]));
    }
    for (int c = 0; c < HALF; c += 16) {
        __m512 wa = ld(kn + c), wb = ld(kn + HALF + c);
        __m512 cv = ld(cs + c), sv = ld(sn + c);
        for (int j = 0; j < NKV; j++) {
            rp kd = kc + ((size_t)j * CAP + pos) * D;
            rp vd = vc + ((size_t)j * CAP + pos) * D;
            apply_chunk_pre(k + j * D, kd, wa, wb, cv, sv, c,
                            _mm512_set1_ps(invk[j]));
            st(vd + c, ld(v + j * D + c));
            st(vd + HALF + c, ld(v + j * D + HALF + c));
        }
    }
}
static void var_chunkouter(rp q, crp k, crp v, crp qn, crp kn, crp cs,
                           crp sn, rp kc, rp vc, int pos) {
    var_chunk(q, k, v, qn, kn, cs, sn, kc, vc, pos, 1);
}
static void var_v2(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                   rp kc, rp vc, int pos) {
    var_chunk(q, k, v, qn, kn, cs, sn, kc, vc, pos, 4);
}

// exploratory, added post-run2 (not pre-registered): v2 with ss8
static void var_v2ss8(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                      rp kc, rp vc, int pos) {
    var_chunk(q, k, v, qn, kn, cs, sn, kc, vc, pos, 8);
}

// ---- hoist: norm+rope vectors live across heads ----
static void var_hoist(rp q, crp k, crp v, crp qn, crp kn, crp cs, crp sn,
                      rp kc, rp vc, int pos) {
    __m512 cv[4], sv[4], wa[4], wb[4];
    for (int c = 0; c < 4; c++) {
        cv[c] = ld(cs + c * 16);
        sv[c] = ld(sn + c * 16);
        wa[c] = ld(qn + c * 16);
        wb[c] = ld(qn + HALF + c * 16);
    }
    for (int j = 0; j < NQ; j++) {
        __m512 inv = _mm512_set1_ps(inv_of(ss_head(q + j * D)));
        for (int c = 0; c < 4; c++)
            apply_chunk_pre(q + j * D, q + j * D, wa[c], wb[c], cv[c], sv[c],
                            c * 16, inv);
    }
    for (int c = 0; c < 4; c++) {
        wa[c] = ld(kn + c * 16);
        wb[c] = ld(kn + HALF + c * 16);
    }
    for (int j = 0; j < NKV; j++) {
        __m512 inv = _mm512_set1_ps(inv_of(ss_head(k + j * D)));
        rp kd = kc + ((size_t)j * CAP + pos) * D;
        rp vd = vc + ((size_t)j * CAP + pos) * D;
        for (int c = 0; c < 4; c++) {
            apply_chunk_pre(k + j * D, kd, wa[c], wb[c], cv[c], sv[c],
                            c * 16, inv);
            st(vd + c * 16, ld(v + j * D + c * 16));
            st(vd + HALF + c * 16, ld(v + j * D + HALF + c * 16));
        }
    }
}

typedef void (*fn)(rp, crp, crp, crp, crp, crp, crp, rp, rp, int);
static const struct {
    const char *name;
    fn f;
} VARS[] = {{"cur", var_cur},   {"curAA", var_cur}, {"ss2", var_ss2},
            {"ss4", var_ss4},   {"ss8", var_ss8},
            {"chunkouter", var_chunkouter},
            {"v2", var_v2},     {"hoist", var_hoist},
            {"ss16x", var_ss16}, {"v2ss8x", var_v2ss8}};
#define NV (int)(sizeof(VARS) / sizeof(VARS[0]))

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static float frand(float scale) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return ((float)(rng_state >> 40) / 8388608.0f - 1.0f) * scale;
}

// ---- exactness ----
static int exactness(void) {
    static float q0[NQ * D], k0[NKV * D], v0[NKV * D], qn[D], kn[D];
    static float cs[HALF], sn[HALF];
    static float qa[NQ * D], qb[NQ * D];
    static float kca[NKV * CAP * D], vca[NKV * CAP * D];
    static float kcb[NKV * CAP * D], vcb[NKV * CAP * D];
    int fails = 0, cases = 0;
    for (int tc = 0; tc < 14; tc++) {
        float scale = 1.0f;
        for (int i = 0; i < NQ * D; i++) q0[i] = frand(2.0f);
        for (int i = 0; i < NKV * D; i++) { k0[i] = frand(2.0f); v0[i] = frand(2.0f); }
        for (int i = 0; i < D; i++) { qn[i] = frand(1.5f); kn[i] = frand(1.5f); }
        for (int i = 0; i < HALF; i++) { cs[i] = frand(1.0f); sn[i] = frand(1.0f); }
        switch (tc) {
        case 1: memset(q0, 0, sizeof q0); memset(k0, 0, sizeof k0); break;
        case 2: // single spike per head
            memset(q0, 0, sizeof q0); memset(k0, 0, sizeof k0);
            for (int j = 0; j < NQ; j++) q0[j * D + j] = 3.0f;
            for (int j = 0; j < NKV; j++) k0[j * D + 127 - j] = -2.0f;
            break;
        case 3: scale = 1e-20f; break;            // subnormal-ish ss
        case 4: scale = 1e-30f; break;            // ss underflows to 0
        case 5: scale = 3e18f; break;             // huge, ss finite
        case 6: scale = 1e6f; break;
        case 7: // +-0 mix
            for (int i = 0; i < NQ * D; i++) q0[i] = (i & 1) ? 0.0f : -0.0f;
            for (int i = 0; i < NKV * D; i++) k0[i] = (i & 1) ? -0.0f : 0.0f;
            break;
        case 8: memset(qn, 0, sizeof qn); break;  // zero q norm weights
        case 9: // negative weights, cos/sin outside [-1,1]
            for (int i = 0; i < D; i++) { qn[i] = -fabsf(qn[i]); kn[i] = -fabsf(kn[i]); }
            for (int i = 0; i < HALF; i++) { cs[i] *= 4.0f; sn[i] *= -4.0f; }
            break;
        case 10: scale = 1e-3f; break;
        case 11: scale = 300.0f; break;
        case 12: // one zero head among normal, denormal v
            memset(q0 + 5 * D, 0, D * sizeof(float));
            memset(k0 + 3 * D, 0, D * sizeof(float));
            for (int i = 0; i < NKV * D; i++) v0[i] = 1e-42f * (float)(i % 7 - 3);
            break;
        case 13: // exact cancellation pairs a == b, a == -b
            for (int j = 0; j < NQ; j++)
                for (int i = 0; i < HALF; i++)
                    q0[j * D + HALF + i] = (j & 1) ? -q0[j * D + i] : q0[j * D + i];
            break;
        }
        if (scale != 1.0f) {
            for (int i = 0; i < NQ * D; i++) q0[i] *= scale;
            for (int i = 0; i < NKV * D; i++) k0[i] *= scale;
        }
        int pos = 37 + tc;
        memcpy(qa, q0, sizeof qa);
        memset(kca, 0x5a, sizeof kca); memset(vca, 0x5a, sizeof vca);
        var_cur(qa, k0, v0, qn, kn, cs, sn, kca, vca, pos);
        for (int vi = 2; vi < NV; vi++) {
            memcpy(qb, q0, sizeof qb);
            memset(kcb, 0x5a, sizeof kcb); memset(vcb, 0x5a, sizeof vcb);
            VARS[vi].f(qb, k0, v0, qn, kn, cs, sn, kcb, vcb, pos);
            int ok = !memcmp(qa, qb, sizeof qa) &&
                     !memcmp(kca, kcb, sizeof kca) &&
                     !memcmp(vca, vcb, sizeof vca);
            cases++;
            if (!ok) {
                fails++;
                printf("EXACT FAIL case=%d var=%s\n", tc, VARS[vi].name);
            }
        }
    }
    printf("exactness: %d/%d variant-cases bit-identical\n", cases - fails,
           cases);
    return fails;
}

// ---- timing: 28 rotating layer sets, pos rotates in cap ----
#define LAYERS 28
static float Q[LAYERS][NQ * D], K[LAYERS][NKV * D], V[LAYERS][NKV * D];
static float QN[LAYERS][D], KN[LAYERS][D];
static float COSR[CAP][HALF], SINR[CAP][HALF];
static float KC[NKV * CAP * D], VC[NKV * CAP * D];

static double cpu_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    if (exactness()) return 1;
    for (int l = 0; l < LAYERS; l++) {
        for (int i = 0; i < NQ * D; i++) Q[l][i] = frand(2.0f);
        for (int i = 0; i < NKV * D; i++) { K[l][i] = frand(2.0f); V[l][i] = frand(2.0f); }
        for (int i = 0; i < D; i++) { QN[l][i] = frand(1.5f); KN[l][i] = frand(1.5f); }
    }
    for (int p = 0; p < CAP; p++)
        for (int i = 0; i < HALF; i++) {
            double ang = p * pow(1e6, -2.0 * i / D);
            COSR[p][i] = (float)cos(ang);
            SINR[p][i] = (float)sin(ang);
        }
    const int ROUNDS = 21, ITERS = 3000;
    static double us[16][64], ratio[16][64];
    for (int r = 0; r < ROUNDS; r++) {
        for (int s = 0; s < NV; s++) {
            int vi = (s + r) % NV; // rotate order
            double t0 = cpu_now();
            for (int it = 0; it < ITERS; it++) {
                int l = it % LAYERS, pos = it % CAP;
                VARS[vi].f(Q[l], K[l], V[l], QN[l], KN[l], COSR[pos],
                           SINR[pos], KC, VC, pos);
            }
            us[vi][r] = (cpu_now() - t0) / ITERS * 1e6;
        }
        for (int vi = 0; vi < NV; vi++) ratio[vi][r] = us[0][r] / us[vi][r];
    }
    printf("rounds=%d iters=%d (1 iter = 1 layer) [VM t1 CPU-time]\n",
           ROUNDS, ITERS);
    for (int vi = 0; vi < NV; vi++) {
        double u[64], rt[64];
        memcpy(u, us[vi], sizeof(double) * ROUNDS);
        memcpy(rt, ratio[vi], sizeof(double) * ROUNDS);
        qsort(u, ROUNDS, sizeof(double), cmp_d);
        qsort(rt, ROUNDS, sizeof(double), cmp_d);
        printf("%-11s median %7.3f us/layer  paired-vs-cur median %.4f "
               "range [%.4f, %.4f]\n",
               VARS[vi].name, u[ROUNDS / 2], rt[ROUNDS / 2], rt[0],
               rt[ROUNDS - 1]);
    }
    double sink = Q[0][0] + KC[12345] + VC[54321];
    printf("sink=%f\n", sink);
    return 0;
}
