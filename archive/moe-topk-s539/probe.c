/* s539 MoE top-k routing exactness, expanded. Links s113 kernels-moe
 * read-only; adds f64 oracle, route_checked (non-finite guard),
 * route_heap (same semantics, bitwise-equal claim), exhaustive /
 * random / non-finite / invariance suites, paired bench with A/A. */
#define _POSIX_C_SOURCE 199309L
#include "../kernels-moe/moe.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#define RC_NONFINITE (-5)
#define MAXE 1024
#define MAXK MAXE /* k=E up to 256 in suites */

/* ---------- deterministic rng ---------- */
static uint64_t rng_state = 0x539539539abcdefULL;
static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static double rng_uniform(void) { /* [0,1) */
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}
static float rng_gauss(void) {
    double u1 = rng_uniform() + 1e-12, u2 = rng_uniform();
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* ---------- variants under test ---------- */
typedef int (*route_fn)(const float *, int, int, float *, int *, float *);

/* Pre-scan guard: reject NaN/+Inf and all-(-Inf) before touching
 * outputs; -Inf allowed as masked expert if >=1 finite logit (its
 * renormalised weight is then exactly 0). Else moe_route unchanged. */
static int route_checked(const float *logits, int E, int k, float *probs,
                         int *ids, float *weights) {
    if (E < 1 || k < 1 || k > E) return MOE_ERR_ROUTE;
    int finite = 0;
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (isnan(v) || v == INFINITY) return RC_NONFINITE;
        if (v != -INFINITY) finite++;
    }
    if (finite == 0) return RC_NONFINITE;
    return moe_route(logits, E, k, probs, ids, weights);
}


/* Branchless exponent-bit pre-scan, same contract as route_checked. */
static int route_checked_bit(const float *logits, int E, int k, float *probs,
                             int *ids, float *weights) {
    if (E < 1 || k < 1 || k > E) return MOE_ERR_ROUTE;
    uint32_t mx = 0;
    int finite = 0;
    for (int i = 0; i < E; i++) {
        uint32_t bits;
        memcpy(&bits, &logits[i], 4);
        uint32_t masked = bits & 0x7fffffffu;
        if (bits == 0xff800000u) masked = 0; /* -Inf: masked expert */
        if (masked > mx) mx = masked;
        finite |= (bits & 0x7f800000u) != 0x7f800000u;
    }
    if (mx >= 0x7f800000u || !finite) return RC_NONFINITE;
    return moe_route(logits, E, k, probs, ids, weights);
}

/* Guard fused into the selection pass (insertion loop copied from
 * s113 moe_route; rejects before writing weights, but ids may be
 * partially written on reject — contract differs from pre-scan). */
static int route_checked_fused(const float *logits, int E, int k,
                               float *probs, int *ids, float *weights) {
    (void)probs;
    if (E < 1 || k < 1 || k > E) return MOE_ERR_ROUTE;
    int finite = 0, filled = 0;
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (isnan(v) || v == INFINITY) return RC_NONFINITE;
        if (v != -INFINITY) finite++;
        if (filled == k && v <= logits[ids[k - 1]]) continue;
        int pos = (filled < k) ? filled : k - 1;
        while (pos > 0 && logits[ids[pos - 1]] < v) {
            ids[pos] = ids[pos - 1];
            pos--;
        }
        ids[pos] = i;
        if (filled < k) filled++;
    }
    if (!finite) return RC_NONFINITE;
    float mx = logits[ids[0]], wsum = 0.0f;
    for (int t = 0; t < k; t++) {
        weights[t] = expf(logits[ids[t]] - mx);
        wsum += weights[t];
    }
    for (int t = 0; t < k; t++) weights[t] /= wsum;
    return MOE_OK;
}


#ifdef __AVX2__
/* AVX2 vector pre-scan, same contract. No VNNI. */
static int route_checked_simd(const float *logits, int E, int k, float *probs,
                              int *ids, float *weights) {
    if (E < 1 || k < 1 || k > E) return MOE_ERR_ROUTE;
    __m256 bad = _mm256_setzero_ps();
    __m256i finite_any = _mm256_setzero_si256();
    const __m256 pinf = _mm256_set1_ps(INFINITY);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    int i = 0;
    for (; i + 8 <= E; i += 8) {
        __m256 v = _mm256_loadu_ps(logits + i);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(v, pinf, _CMP_EQ_OQ));
        __m256i expb = _mm256_and_si256(_mm256_castps_si256(v), exp_mask);
        __m256i nonfinite = _mm256_cmpeq_epi32(expb, exp_mask);
        finite_any = _mm256_or_si256(finite_any,
                                     _mm256_xor_si256(nonfinite,
                                         _mm256_set1_epi32(-1)));
    }
    if (_mm256_movemask_ps(bad)) return RC_NONFINITE;
    int finite = _mm256_movemask_ps(_mm256_castsi256_ps(finite_any)) != 0;
    for (; i < E; i++) {
        float v = logits[i];
        if (isnan(v) || v == INFINITY) return RC_NONFINITE;
        if (v != -INFINITY) finite = 1;
    }
    if (!finite) return RC_NONFINITE;
    return moe_route(logits, E, k, probs, ids, weights);
}
#endif

/* Min-heap top-k, root = worst selected (smallest logit; among equal
 * logits the largest id). Scan ids ascending, replace root only on
 * strict >, so ties keep lower ids — same set/order as moe_route.
 * Final ids sorted descending logit / ascending id, then the same
 * expf renormalise sequence, so weights should be bitwise equal. */
static int heap_worse(const float *logits, int a, int b) {
    if (logits[a] != logits[b]) return logits[a] < logits[b];
    return a > b;
}
static int route_heap(const float *logits, int E, int k, float *probs,
                      int *ids, float *weights) {
    (void)probs;
    if (E < 1 || k < 1 || k > E) return MOE_ERR_ROUTE;
    int size = 0;
    for (int i = 0; i < E; i++) {
        if (size < k) {
            int pos = size++;
            ids[pos] = i;
            while (pos > 0) {
                int parent = (pos - 1) / 2;
                if (!heap_worse(logits, ids[pos], ids[parent])) break;
                int t = ids[pos]; ids[pos] = ids[parent]; ids[parent] = t;
                pos = parent;
            }
        } else if (logits[i] > logits[ids[0]]) {
            ids[0] = i;
            int pos = 0;
            for (;;) {
                int l = 2 * pos + 1, r = l + 1, worst = pos;
                if (l < size && heap_worse(logits, ids[l], ids[worst])) worst = l;
                if (r < size && heap_worse(logits, ids[r], ids[worst])) worst = r;
                if (worst == pos) break;
                int t = ids[pos]; ids[pos] = ids[worst]; ids[worst] = t;
                pos = worst;
            }
        }
    }
    /* sort ids descending logit, ascending id on ties (insertion, k small) */
    for (int a = 1; a < k; a++) {
        int id = ids[a], b = a - 1;
        while (b >= 0 && (logits[ids[b]] < logits[id] ||
                          (logits[ids[b]] == logits[id] && ids[b] > id))) {
            ids[b + 1] = ids[b]; b--;
        }
        ids[b + 1] = id;
    }
    float mx = logits[ids[0]], wsum = 0.0f;
    for (int t = 0; t < k; t++) {
        weights[t] = expf(logits[ids[t]] - mx);
        wsum += weights[t];
    }
    for (int t = 0; t < k; t++) weights[t] /= wsum;
    return MOE_OK;
}

/* ---------- independent f64 oracle: full sort ---------- */
static const float *oracle_logits;
static int oracle_cmp(const void *pa, const void *pb) {
    int a = *(const int *)pa, b = *(const int *)pb;
    if (oracle_logits[a] != oracle_logits[b])
        return oracle_logits[a] > oracle_logits[b] ? -1 : 1;
    return a < b ? -1 : 1;
}
static void oracle_route(const float *logits, int E, int k, int *ids,
                         double *weights) {
    int order[MAXE];
    for (int i = 0; i < E; i++) order[i] = i;
    oracle_logits = logits;
    qsort(order, (size_t)E, sizeof(int), oracle_cmp);
    double mx = (double)logits[order[0]], sum = 0.0;
    for (int t = 0; t < k; t++) {
        ids[t] = order[t];
        weights[t] = exp((double)logits[order[t]] - mx);
        sum += weights[t];
    }
    for (int t = 0; t < k; t++) weights[t] /= sum;
}

/* ---------- exactness harness ---------- */
static long gate_fails = 0;
static double max_werr = 0.0, max_sumerr = 0.0;
static long cases_checked = 0;

static void check_case(const float *logits, int E, int k, const char *tag) {
    float probs[MAXE], w[MAXK], w2[MAXK];
    int ids[MAXK], ids2[MAXK], oids[MAXK];
    double ow[MAXK];
    cases_checked++;
    int rc = moe_route(logits, E, k, probs, ids, w);
    if (rc != MOE_OK) {
        if (gate_fails < 10) printf("FAIL %s E=%d k=%d rc=%d\n", tag, E, k, rc);
        gate_fails++; return;
    }
    oracle_route(logits, E, k, oids, ow);
    double sum = 0.0;
    for (int t = 0; t < k; t++) {
        sum += (double)w[t];
        double err = fabs((double)w[t] - ow[t]);
        if (err > max_werr) max_werr = err;
        if (ids[t] != oids[t] || err > 2e-6) {
            if (gate_fails < 10)
                printf("FAIL %s E=%d k=%d t=%d id %d vs oracle %d w %.9g vs %.9g\n",
                       tag, E, k, t, ids[t], oids[t], (double)w[t], ow[t]);
            gate_fails++;
        }
    }
    double serr = fabs(sum - 1.0);
    if (serr > max_sumerr) max_sumerr = serr;
    if (serr > 5e-6) {
        if (gate_fails < 10) printf("FAIL %s E=%d k=%d sum=%.9g\n", tag, E, k, sum);
        gate_fails++;
    }
    /* heap + checked must be bitwise identical on finite inputs */
    route_fn alt[5] = {route_heap, route_checked, route_checked_bit,
                       route_checked_fused, route_checked_simd};
    const char *name[5] = {"heap", "checked", "checked_bit",
                           "checked_fused", "checked_simd"};
    for (int v = 0; v < 5; v++) {
        memset(ids2, 0x5a, sizeof ids2); memset(w2, 0x5a, sizeof w2);
        int rc2 = alt[v](logits, E, k, probs, ids2, w2);
        if (rc2 != MOE_OK || memcmp(ids, ids2, sizeof(int) * (size_t)k) != 0 ||
            memcmp(w, w2, sizeof(float) * (size_t)k) != 0) {
            if (gate_fails < 10)
                printf("FAIL %s %s not bitwise E=%d k=%d rc=%d\n", tag, name[v], E, k, rc2);
            gate_fails++;
        }
    }
}

static void exhaustive(void) {
    float logits[16];
    long before = cases_checked;
    for (int E = 1; E <= 10; E++)
        for (int mask = 0; mask < (1 << E); mask++) {
            for (int i = 0; i < E; i++) logits[i] = (mask >> i) & 1 ? 1.0f : 0.0f;
            for (int k = 1; k <= E; k++) check_case(logits, E, k, "binary");
        }
    printf("exhaustive binary E<=10: %ld cases\n", cases_checked - before);
    before = cases_checked;
    const float vals[3] = {-1.0f, 0.0f, 2.0f};
    for (int E = 1; E <= 8; E++) {
        long total = 1;
        for (int i = 0; i < E; i++) total *= 3;
        for (long code = 0; code < total; code++) {
            long c = code;
            for (int i = 0; i < E; i++) { logits[i] = vals[c % 3]; c /= 3; }
            for (int k = 1; k <= E; k++) check_case(logits, E, k, "ternary");
        }
    }
    printf("exhaustive ternary E<=8: %ld cases\n", cases_checked - before);
}

enum { D_GAUSS, D_QUANT, D_BIG, D_SMALL, D_SHIFT_UP, D_SHIFT_DN, D_ASC,
       D_DESC, D_CONST, D_SPIKE, D_N };
static const char *dist_name[D_N] = {"gauss", "quant0.5", "x30", "x0.01",
    "+100", "-100", "ascending", "descending", "constant", "spike"};
static void gen_dist(float *logits, int E, int dist) {
    for (int i = 0; i < E; i++) {
        float g = rng_gauss();
        switch (dist) {
        case D_GAUSS: logits[i] = g; break;
        case D_QUANT: logits[i] = roundf(g * 2.0f) * 0.5f; break;
        case D_BIG: logits[i] = g * 30.0f; break;
        case D_SMALL: logits[i] = g * 0.01f; break;
        case D_SHIFT_UP: logits[i] = g + 100.0f; break;
        case D_SHIFT_DN: logits[i] = g - 100.0f; break;
        case D_ASC: logits[i] = (float)i * 0.05f + g * 0.001f; break;
        case D_DESC: logits[i] = (float)(E - i) * 0.05f + g * 0.001f; break;
        case D_CONST: logits[i] = 1.25f; break;
        case D_SPIKE: logits[i] = (i == E / 3) ? 5.0f : g * 0.01f; break;
        }
    }
}

static void random_suites(void) {
    const int Es[] = {1, 2, 3, 8, 64, 128, 256};
    const int ks[] = {1, 2, 4, 8, 16, 32};
    float logits[MAXE];
    long before = cases_checked;
    for (unsigned ei = 0; ei < sizeof Es / sizeof *Es; ei++)
        for (unsigned ki = 0; ki < sizeof ks / sizeof *ks; ki++) {
            int E = Es[ei], k = ks[ki];
            if (k > E) continue;
            for (int d = 0; d < D_N; d++)
                for (int trial = 0; trial < 100; trial++) {
                    gen_dist(logits, E, d);
                    check_case(logits, E, k, dist_name[d]);
                }
        }
    /* k=E for every E/dist (full softmax boundary) */
    for (unsigned ei = 0; ei < sizeof Es / sizeof *Es; ei++) {
        int E = Es[ei];
        for (int d = 0; d < D_N; d++)
            for (int trial = 0; trial < 50; trial++) {
                gen_dist(logits, E, d);
                check_case(logits, E, E, "k=E");
            }
    }
    printf("random suites: %ld cases\n", cases_checked - before);
}

static void boundaries(void) {
    float probs[MAXE], w[MAXK]; int ids[MAXK];
    float logits[MAXE];
    /* k=1 weight exactly 1.0f; E=1; constant ids 0..k-1 */
    int bad = 0;
    for (int trial = 0; trial < 1000; trial++) {
        gen_dist(logits, 128, D_GAUSS);
        moe_route(logits, 128, 1, probs, ids, w);
        float one = 1.0f;
        if (memcmp(&w[0], &one, 4) != 0) bad++;
    }
    logits[0] = -3.5f;
    moe_route(logits, 1, 1, probs, ids, w);
    if (ids[0] != 0 || w[0] != 1.0f) bad++;
    for (int i = 0; i < 64; i++) logits[i] = 0.75f;
    moe_route(logits, 64, 8, probs, ids, w);
    for (int t = 0; t < 8; t++)
        if (ids[t] != t || fabsf(w[t] - 0.125f) > 1e-6f) bad++;
    printf("boundaries: k=1 exact-1.0/E=1/constant bad=%d\n", bad);
    gate_fails += bad;
}

static void nonfinite(void) {
    float probs[MAXE], w[MAXK], w2[MAXK];
    int ids[MAXK], ids2[MAXK];
    struct { const char *name; float v; int pos; } cases[] = {
        {"NaN first", NAN, 0}, {"NaN middle", NAN, 4}, {"NaN last", NAN, 7},
        {"+Inf first", INFINITY, 0}, {"+Inf last", INFINITY, 7},
        {"-Inf middle", -INFINITY, 4},
    };
    printf("non-finite matrix E=8 k=3 (base logits 0..7 *0.1):\n");
    for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++) {
        float logits[8];
        for (int i = 0; i < 8; i++) logits[i] = (float)i * 0.1f;
        logits[cases[c].pos] = cases[c].v;
        int rc = moe_route(logits, 8, 3, probs, ids, w);
        int nanw = 0;
        for (int t = 0; t < 3; t++) if (isnan(w[t])) nanw++;
        for (int t = 0; t < 3; t++) { ids2[t] = -777; w2[t] = -777.0f; }
        int rc2 = route_checked(logits, 8, 3, probs, ids2, w2);
        int untouched = (ids2[0] == -777 && w2[0] == -777.0f);
        printf("  %-12s moe_route rc=%d ids={%d,%d,%d} nan_weights=%d/3 | "
               "checked rc=%d untouched=%d\n",
               cases[c].name, rc, ids[0], ids[1], ids[2], nanw, rc2,
               untouched);
        /* gate on checked contract only; moe_route behaviour is observed */
        int expect_reject = !(cases[c].v == -INFINITY);
        if (expect_reject && (rc2 != RC_NONFINITE || !untouched)) gate_fails++;
        if (!expect_reject && rc2 != MOE_OK) gate_fails++;
        if (route_checked_bit(logits, 8, 3, probs, ids2, w2) !=
            (expect_reject ? RC_NONFINITE : MOE_OK)) gate_fails++;
        if (route_checked_fused(logits, 8, 3, probs, ids2, w2) !=
            (expect_reject ? RC_NONFINITE : MOE_OK)) gate_fails++;
        if (route_checked_simd(logits, 8, 3, probs, ids2, w2) !=
            (expect_reject ? RC_NONFINITE : MOE_OK)) gate_fails++;
    }
    /* all -Inf / all +Inf */
    for (int s = 0; s < 2; s++) {
        float logits[8];
        for (int i = 0; i < 8; i++) logits[i] = s ? INFINITY : -INFINITY;
        int rc = moe_route(logits, 8, 3, probs, ids, w);
        int nanw = 0;
        for (int t = 0; t < 3; t++) if (isnan(w[t])) nanw++;
        int rc2 = route_checked(logits, 8, 3, probs, ids2, w2);
        printf("  all %sInf: moe_route rc=%d nan_weights=%d/3 | checked rc=%d\n",
               s ? "+" : "-", rc, nanw, rc2);
        if (rc2 != RC_NONFINITE) gate_fails++;
    }
    /* masked: only 2 finite, k=4 -> -Inf selected with weight exactly 0,
     * checked must allow and match moe_route bitwise */
    float logits[8] = {-INFINITY, 1.0f, -INFINITY, 0.0f,
                       -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int rc = moe_route(logits, 8, 4, probs, ids, w);
    int rc2 = route_checked(logits, 8, 4, probs, ids2, w2);
    printf("  masked 2-finite k=4: rc=%d/%d ids={%d,%d,%d,%d} "
           "w={%.6g,%.6g,%.6g,%.6g} bitwise=%d\n",
           rc, rc2, ids[0], ids[1], ids[2], ids[3],
           (double)w[0], (double)w[1], (double)w[2], (double)w[3],
           memcmp(ids, ids2, sizeof(int) * 4) == 0 &&
           memcmp(w, w2, sizeof(float) * 4) == 0);
    if (rc2 != MOE_OK || w[2] != 0.0f || w[3] != 0.0f) gate_fails++;
}


static void nan_sweep(void) {
    float probs[MAXE], w[MAXK], w2[MAXK];
    int ids[MAXK], ids2[MAXK];
    printf("NaN position sweep E=8 k=3 ascending base:\n  ");
    for (int pos = 0; pos < 8; pos++) {
        float logits[8];
        for (int i = 0; i < 8; i++) logits[i] = (float)i * 0.1f;
        logits[pos] = NAN;
        moe_route(logits, 8, 3, probs, ids, w);
        int nanw = 0;
        for (int t = 0; t < 3; t++) if (isnan(w[t])) nanw++;
        printf("pos%d:%s ", pos, nanw ? "POISON" : "benign");
    }
    printf("\nNaN random injection E=128 k=8 gauss, 1000 trials:\n");
    int poison = 0, benign = 0, wrong = 0;
    for (int trial = 0; trial < 1000; trial++) {
        float logits[MAXE], masked[MAXE];
        gen_dist(logits, 128, D_GAUSS);
        int pos = (int)(rng_uniform() * 128);
        memcpy(masked, logits, sizeof(float) * 128);
        logits[pos] = NAN; masked[pos] = -INFINITY;
        moe_route(logits, 128, 8, probs, ids, w);
        moe_route(masked, 128, 8, probs, ids2, w2);
        int nanw = 0;
        for (int t = 0; t < 8; t++) if (isnan(w[t])) nanw++;
        if (nanw) poison++;
        else if (memcmp(ids, ids2, sizeof(int) * 8) == 0 &&
                 memcmp(w, w2, sizeof(float) * 8) == 0) benign++;
        else wrong++;
    }
    printf("  poisoned=%d benign=%d wrong-finite=%d /1000\n",
           poison, benign, wrong);
}

static void invariances(void) {
    float probs[MAXE], w[MAXK], w2[MAXK];
    int ids[MAXK], ids2[MAXK];
    float base[MAXE], shifted[MAXE];
    const float cs[] = {-100.0f, -10.0f, 10.0f, 100.0f, 1e6f, 1e8f};
    printf("shift invariance E=128 k=8, 200 gauss trials:\n");
    for (unsigned ci = 0; ci < sizeof cs / sizeof *cs; ci++) {
        int id_mismatch_cases = 0;
        double maxdw = 0.0;
        rng_state = 0x1234567ULL; /* same base set per c */
        for (int trial = 0; trial < 200; trial++) {
            gen_dist(base, 128, D_GAUSS);
            for (int i = 0; i < 128; i++) shifted[i] = base[i] + cs[ci];
            moe_route(base, 128, 8, probs, ids, w);
            moe_route(shifted, 128, 8, probs, ids2, w2);
            if (memcmp(ids, ids2, sizeof(int) * 8) != 0) id_mismatch_cases++;
            for (int t = 0; t < 8; t++) {
                double d = fabs((double)w[t] - (double)w2[t]);
                if (d > maxdw) maxdw = d;
            }
        }
        printf("  c=%-8g id_mismatch_cases=%d/200 max|dw|=%.3g\n",
               (double)cs[ci], id_mismatch_cases, maxdw);
        if (fabsf(cs[ci]) <= 100.0f && (id_mismatch_cases || maxdw > 5e-6)) /* 5e-6 sanity gate; H5 1e-6 line judged in README */
            gate_fails++;
    }
    /* permutation equivariance, distinct logits */
    int perm_bad = 0;
    for (int trial = 0; trial < 200; trial++) {
        gen_dist(base, 128, D_GAUSS);
        int perm[128];
        for (int i = 0; i < 128; i++) perm[i] = i;
        for (int i = 127; i > 0; i--) {
            int j = (int)(rng_uniform() * (i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int i = 0; i < 128; i++) shifted[i] = base[perm[i]];
        moe_route(base, 128, 8, probs, ids, w);
        moe_route(shifted, 128, 8, probs, ids2, w2);
        for (int t = 0; t < 8; t++)
            if (perm[ids2[t]] != ids[t] || w2[t] != w[t]) perm_bad++;
    }
    printf("permutation equivariance: bad slots=%d/1600\n", perm_bad);
    gate_fails += perm_bad;
    /* underflow gaps */
    const float gaps[] = {80.0f, 90.0f, 100.0f, 110.0f, 200.0f};
    printf("underflow E=8 k=4 logits {0,-gap,-gap-1,-gap-2,...}:\n");
    for (unsigned gi = 0; gi < sizeof gaps / sizeof *gaps; gi++) {
        float logits[8];
        logits[0] = 0.0f;
        for (int i = 1; i < 8; i++) logits[i] = -gaps[gi] - (float)(i - 1);
        moe_route(logits, 8, 4, probs, ids, w);
        double exact = exp(-(double)gaps[gi]) /
                       (1.0 + exp(-(double)gaps[gi]) * 1.582);
        double rel = exact > 0 ? fabs((double)w[1] - exact) / exact : 0.0;
        printf("  gap=%-6g w1=%.6g (f64 %.6g rel_err=%.3g) sum=%.9g\n",
               (double)gaps[gi], (double)w[1], exact, rel,
               (double)w[0] + w[1] + w[2] + w[3]);
    }
}

/* ---------- bench: interleaved paired, A/A control ---------- */
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
}

#define NVEC 64
#define ROUNDS 11
static float bench_vecs[NVEC][MAXE];
static volatile double bench_sink;

static void bench_shape(int E, int k, int ascending) {
    route_fn fns[7] = {moe_route, route_heap, route_checked,
                       route_checked_bit, route_checked_fused,
                       route_checked_simd, moe_route};
    for (int v = 0; v < NVEC; v++)
        for (int i = 0; i < E; i++)
            bench_vecs[v][i] = ascending ? (float)i * 0.01f : rng_gauss();
    long reps = 1200000L / E;
    if (ascending) reps /= 10;
    if (reps < 500) reps = 500;
    double per_round[7][ROUNDS];
    float probs[MAXE], w[MAXK]; int ids[MAXK];
    for (int r = 0; r < ROUNDS; r++) {
        for (int o = 0; o < 7; o++) {
            int v = (o + r) % 7; /* rotate order */
            double t0 = now_ns();
            double acc = 0.0;
            for (long rep = 0; rep < reps; rep++) {
                fns[v](bench_vecs[rep % NVEC], E, k, probs, ids, w);
                acc += ids[0] + (double)w[0];
            }
            per_round[v][r] = (now_ns() - t0) / (double)reps;
            bench_sink += acc;
        }
    }
    double med[7], ratio_med[7];
    for (int v = 0; v < 7; v++) {
        double tmp[ROUNDS]; memcpy(tmp, per_round[v], sizeof tmp);
        med[v] = median(tmp, ROUNDS);
        double ratios[ROUNDS];
        for (int r = 0; r < ROUNDS; r++)
            ratios[r] = per_round[v][r] / per_round[0][r];
        ratio_med[v] = median(ratios, ROUNDS);
    }
    printf("bench %s E=%-5d k=%-3d insert=%7.1fns heap x%.2f checked x%.2f "
           "chkbit x%.2f chkfused x%.2f chksimd x%.2f AA x%.2f\n",
           ascending ? "asc " : "rand", E, k, med[0], ratio_med[1],
           ratio_med[2], ratio_med[3], ratio_med[4], ratio_med[5],
           ratio_med[6]);
}

int main(int argc, char **argv) {
    int bench = argc > 1 && strcmp(argv[1], "bench") == 0;
    if (!bench) {
        exhaustive();
        random_suites();
        boundaries();
        nonfinite();
        nan_sweep();
        invariances();
        printf("TOTAL cases=%ld gate_fails=%ld max_weight_err=%.3g "
               "max_sum_err=%.3g\n",
               cases_checked, gate_fails, max_werr, max_sumerr);
        printf(gate_fails ? "GATES FAIL\n" : "ALL GATES PASS\n");
        return gate_fails ? 1 : 0;
    }
    FILE *f = fopen("/proc/loadavg", "r");
    char buf[128] = {0};
    if (f) { if (!fgets(buf, sizeof buf, f)) buf[0] = 0; fclose(f); }
    printf("loadavg: %s", buf);
    const int Es[] = {64, 128, 256, 512, 1024};
    const int ks[] = {1, 4, 8, 16, 32};
    for (unsigned ei = 0; ei < sizeof Es / sizeof *Es; ei++)
        for (unsigned ki = 0; ki < sizeof ks / sizeof *ks; ki++)
            bench_shape(Es[ei], ks[ki], 0);
    const int asc[][2] = {{256, 8}, {256, 32}, {1024, 8}, {1024, 32},
                          {128, 8}, {64, 8}};
    for (unsigned i = 0; i < sizeof asc / sizeof *asc; i++)
        bench_shape(asc[i][0], asc[i][1], 1);
    printf("sink=%g\n", (double)bench_sink);
    return 0;
}
