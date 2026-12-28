// s478 decode dispatch overhead micro [VM t1].
// Simulated step = 196 matvec dispatches (28 layers x 7,
// 6 Q4 + 1 Q6 per layer), stub kernels identical body.
// See README.md hypotheses (committed before runs).
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 28
#define PER_LAYER 7
#define N (LAYERS * PER_LAYER) /* 196 */
#define NQ4 168
#define NQ6 28

typedef struct { long rows, cols; uint64_t seed; } Rep;
typedef struct { long rows, cols; int kind; int rep_idx; } Desc;
typedef uint64_t (*StubFn)(const Rep *, size_t, uint64_t);
typedef struct { StubFn fn; const Rep *rep; long rows, cols; } Pre;

static Rep q4store[NQ4], q6store[NQ6];
static Desc descs[N], shuffled[N];
static Pre pres[N];
static const Rep *rep_ptrs[N];

__attribute__((noinline)) static uint64_t q4_stub(const Rep *r, size_t acts, uint64_t acc) {
    return acc + r->seed + (uint64_t)acts + (uint64_t)(r->rows ^ r->cols);
}
__attribute__((noinline)) static uint64_t q6_stub(const Rep *r, size_t acts, uint64_t acc) {
    return acc + r->seed + (uint64_t)acts + (uint64_t)(r->rows ^ r->cols);
}
__attribute__((noinline)) static uint64_t fb_stub(const Rep *r, size_t acts, uint64_t acc) {
    return acc + r->seed + (uint64_t)acts + (uint64_t)(r->rows ^ r->cols);
}
__attribute__((noinline)) static uint64_t misc_a(uint64_t acc) { return acc + 1; }
__attribute__((noinline)) static uint64_t misc_b(uint64_t acc) { return acc + 2; }

static void setup(void) {
    // per-layer shapes q,k,v,wo,gate,up,down; kind2 at down
    static const long shapes[PER_LAYER][2] = {
        {2048,1024},{1024,1024},{1024,1024},{1024,2048},
        {3072,1024},{3072,1024},{1024,3072}};
    int i4 = 0, i6 = 0;
    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < PER_LAYER; j++) {
            int i = l * PER_LAYER + j;
            descs[i].rows = shapes[j][0];
            descs[i].cols = shapes[j][1];
            if (j == PER_LAYER - 1) {
                descs[i].kind = 2; descs[i].rep_idx = i6;
                q6store[i6] = (Rep){shapes[j][0], shapes[j][1],
                                    0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1)};
                rep_ptrs[i] = &q6store[i6];
                pres[i] = (Pre){q6_stub, &q6store[i6], shapes[j][0], shapes[j][1]};
                i6++;
            } else {
                descs[i].kind = 1; descs[i].rep_idx = i4;
                q4store[i4] = (Rep){shapes[j][0], shapes[j][1],
                                    0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1)};
                rep_ptrs[i] = &q4store[i4];
                pres[i] = (Pre){q4_stub, &q4store[i4], shapes[j][0], shapes[j][1]};
                i4++;
            }
        }
    }
    memcpy(shuffled, descs, sizeof descs);
    uint64_t s = 0x123456789abcdefULL; // fixed-seed shuffle
    for (int i = N - 1; i > 0; i--) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        int j = (int)((s >> 33) % (uint64_t)(i + 1));
        Desc t = shuffled[i]; shuffled[i] = shuffled[j]; shuffled[j] = t;
    }
}

// Engine form: len asserts + kind if/else + store index + call.
static uint64_t run_cur(const Desc *ds, long steps, size_t xlen, size_t ylen) {
    uint64_t acc = 0;
    for (long st = 0; st < steps; st++) {
        for (int i = 0; i < N; i++) {
            const Desc *w = &ds[i];
            if (!(xlen >= (size_t)w->cols && ylen >= (size_t)w->rows)) abort();
            size_t acts = (size_t)w->cols / 256;
            if (w->kind == 1) {
                if (w->rep_idx >= NQ4) abort();
                if (acts < (size_t)w->cols / 256) abort();
                acc = q4_stub(&q4store[w->rep_idx], acts, acc);
            } else if (w->kind == 2) {
                if (w->rep_idx >= NQ6) abort();
                if (acts < (size_t)w->cols / 256) abort();
                acc = q6_stub(&q6store[w->rep_idx], acts, acc);
            } else {
                acc = fb_stub(&q4store[0], acts, acc);
            }
        }
    }
    return acc;
}
static uint64_t v_cur(long steps, size_t x, size_t y) { return run_cur(descs, steps, x, y); }
static uint64_t v_curAA(long steps, size_t x, size_t y) { return run_cur(descs, steps, x, y); }
static uint64_t v_shuffled(long steps, size_t x, size_t y) { return run_cur(shuffled, steps, x, y); }

static uint64_t v_preresolved(long steps, size_t xlen, size_t ylen) {
    uint64_t acc = 0;
    for (long st = 0; st < steps; st++) {
        for (int i = 0; i < N; i++) {
            const Pre *p = &pres[i];
            if (!(xlen >= (size_t)p->cols && ylen >= (size_t)p->rows)) abort();
            acc = p->fn(p->rep, (size_t)p->cols / 256, acc);
        }
    }
    return acc;
}
static uint64_t v_nodispatch(long steps, size_t xlen, size_t ylen) {
    (void)xlen; (void)ylen;
    uint64_t acc = 0;
    for (long st = 0; st < steps; st++) {
        for (int i = 0; i < N; i++) {
            const Rep *r = rep_ptrs[i];
            acc = acc + r->seed + (uint64_t)(r->cols / 256)
                + (uint64_t)(r->rows ^ r->cols);
        }
    }
    return acc;
}
static uint64_t v_misc58(long steps, size_t x, size_t y) {
    (void)x; (void)y;
    static const int mode[58] = {0}; // attn/qk/embed/fused, all same outcome
    uint64_t acc = 0;
    for (long st = 0; st < steps; st++)
        for (int i = 0; i < 58; i++)
            acc = (mode[i] == 0) ? misc_a(acc) : misc_b(acc);
    return acc;
}
static uint64_t clock_pairs(long steps, int pairs) {
    uint64_t acc = 0;
    for (long st = 0; st < steps; st++) {
        for (int i = 0; i < pairs; i++) {
            struct timespec a, b;
            clock_gettime(CLOCK_MONOTONIC, &a);
            clock_gettime(CLOCK_MONOTONIC, &b);
            acc += (uint64_t)(b.tv_nsec - a.tv_nsec)
                 + (uint64_t)(b.tv_sec - a.tv_sec) * 1000000000ULL;
        }
        acc += 1; // counters kept in all clock variants
    }
    return acc;
}
static uint64_t v_clock284(long s, size_t x, size_t y) { (void)x; (void)y; return clock_pairs(s, 284); }
static uint64_t v_clock1(long s, size_t x, size_t y) { (void)x; (void)y; return clock_pairs(s, 1); }
static uint64_t v_clock0(long s, size_t x, size_t y) { (void)x; (void)y; return clock_pairs(s, 0); }

typedef uint64_t (*Variant)(long, size_t, size_t);
static const struct { const char *name; Variant fn; long steps; } VARIANTS[] = {
    {"cur", v_cur, 5000}, {"curAA", v_curAA, 5000},
    {"preresolved", v_preresolved, 5000},
    {"nodispatch", v_nodispatch, 5000},
    {"shuffled", v_shuffled, 5000},
    {"misc58", v_misc58, 5000},
    {"clock284", v_clock284, 5000},
    {"clock1", v_clock1, 5000},
    {"clock0", v_clock0, 5000},
};
#define NV (sizeof VARIANTS / sizeof VARIANTS[0])
#define ROUNDS 31

static double cpu_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}
static int cmp_double(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
}

int main(void) {
    setup();
    // exactness: dispatch variants identical checksum, 1 step
    uint64_t ref = v_cur(1, 3072, 3072);
    struct { const char *n; Variant f; } exact[] = {
        {"curAA", v_curAA}, {"preresolved", v_preresolved},
        {"nodispatch", v_nodispatch}, {"shuffled", v_shuffled}};
    int ok = 1;
    for (size_t i = 0; i < sizeof exact / sizeof exact[0]; i++) {
        uint64_t c = exact[i].f(1, 3072, 3072);
        printf("exact %-12s checksum=%016lx %s\n", exact[i].n,
               (unsigned long)c, c == ref ? "MATCH" : "MISMATCH");
        if (c != ref) ok = 0;
    }
    printf("exact misc58 checksum=%lu (expect 58)\n",
           (unsigned long)v_misc58(1, 3072, 3072));
    if (!ok) { printf("EXACTNESS FAIL\n"); return 1; }

    static double us[NV][ROUNDS];
    volatile uint64_t sink = 0;
    for (int r = 0; r < ROUNDS; r++) {
        for (size_t k = 0; k < NV; k++) {
            size_t vi = (k + (size_t)r) % NV; // rotate order
            double t0 = cpu_now();
            sink += VARIANTS[vi].fn(VARIANTS[vi].steps, 3072, 3072);
            double t1 = cpu_now();
            us[vi][r] = (t1 - t0) / (double)VARIANTS[vi].steps * 1e6;
        }
    }
    printf("sink=%lu rounds=%d steps/round=%ld [VM t1 CPU-time]\n",
           (unsigned long)sink, ROUNDS, VARIANTS[0].steps);
    double med[NV];
    for (size_t vi = 0; vi < NV; vi++) {
        double tmp[ROUNDS]; memcpy(tmp, us[vi], sizeof tmp);
        med[vi] = median(tmp, ROUNDS);
        printf("%-12s median_us_per_step=%.3f min=%.3f max=%.3f\n",
               VARIANTS[vi].name, med[vi], tmp[0], tmp[ROUNDS - 1]);
    }
    // paired per-round deltas/ratios vs cur (index 0)
    for (size_t vi = 1; vi < NV; vi++) {
        double ratio[ROUNDS], delta[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) {
            ratio[r] = us[vi][r] / us[0][r];
            delta[r] = us[0][r] - us[vi][r]; // cur minus variant
        }
        double rt[ROUNDS], dt[ROUNDS];
        memcpy(rt, ratio, sizeof rt); memcpy(dt, delta, sizeof dt);
        printf("paired %-12s ratio_vs_cur_median=%.4f range=[%.4f,%.4f] "
               "cur_minus_variant_us_median=%.3f range=[%.3f,%.3f]\n",
               VARIANTS[vi].name, median(rt, ROUNDS), rt[0], rt[ROUNDS - 1],
               median(dt, ROUNDS), dt[0], dt[ROUNDS - 1]);
    }
    // clock pairs priced against clock0 (index 8)
    for (size_t vi = 6; vi < 8; vi++) {
        double delta[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) delta[r] = us[vi][r] - us[8][r];
        double dt[ROUNDS]; memcpy(dt, delta, sizeof dt);
        printf("paired %-12s minus_clock0_us_median=%.3f range=[%.3f,%.3f]\n",
               VARIANTS[vi].name, median(dt, ROUNDS), dt[0], dt[ROUNDS - 1]);
    }
    return 0;
}
