#define _POSIX_C_SOURCE 200809L
#include "regime.h"
#include <stdio.h>
#include <time.h>

static uint64_t rng_state = 0x417417417ULL;
static uint32_t rng(void) { /* splitmix64 */
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(z ^ (z >> 31));
}
static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof *v, cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int fails = 0;
static void check_exact(size_t T, size_t rows, size_t cols, int corner) {
    uint8_t *u = malloc(rows*cols?rows*cols:1);
    int8_t *q = malloc(T * cols ? T * cols : 1);
    int32_t *ref = malloc((T * rows ? T * rows : 1) * 4);
    int32_t *out = malloc((T * rows ? T * rows : 1) * 4);
    for (size_t i = 0; i < rows * cols; i++)
        u[i] = corner ? 15 : (uint8_t)(rng() % 16);
    for (size_t i = 0; i < T * cols; i++)
        q[i] = corner ? ((i & 1) ? -127 : 127)
                      : (int8_t)((int)(rng() % 255) - 127);
    kern_oracle(u, q, ref, T, rows, cols);
    enum regime_kernel ks[] = {RK_ORACLE, RK_DECODE, RK_REPEAT, RK_BLOCKED};
    for (int k = 0; k < 4; k++) {
        memset(out, 0xA5, T * rows * 4);
        regime_kernel_fn(ks[k])(u, q, out, T, rows, cols);
        size_t bad = 0;
        for (size_t i = 0; i < T * rows; i++) bad += out[i] != ref[i];
        if (bad) { printf("EXACT FAIL %s T=%zu %zux%zu corner=%d bad=%zu\n",
                          regime_name(ks[k]), T, rows, cols, corner, bad);
                   fails++; }
    }
    { /* blocked_t needs qt[c*T+t] */
        int8_t *qt = malloc(T * cols ? T * cols : 1);
        for (size_t t = 0; t < T; t++)
            for (size_t c = 0; c < cols; c++) qt[c * T + t] = q[t * cols + c];
        memset(out, 0xA5, T * rows * 4);
        kern_blocked_t(u, qt, out, T, rows, cols);
        size_t bad = 0;
        for (size_t i = 0; i < T * rows; i++) bad += out[i] != ref[i];
        if (bad) { printf("EXACT FAIL blocked_t T=%zu %zux%zu bad=%zu\n", T, rows, cols, bad); fails++; }
        free(qt);
    }
    /* auto selector path too */
    memset(out, 0xA5, T * rows * 4);
    unsetenv("RATTLE_REGIME");
    regime_run(u, q, out, T, rows, cols);
    size_t bad = 0;
    for (size_t i = 0; i < T * rows; i++) bad += out[i] != ref[i];
    if (bad) { printf("EXACT FAIL auto T=%zu %zux%zu bad=%zu\n", T, rows, cols, bad); fails++; }
    free(u); free(q); free(ref); free(out);
}

static void check_selector(void) {
    struct { size_t T, rows, cols; enum regime_kernel want; } cases[] = {
        {0, 3072, 1024, RK_NONE}, {1, 3072, 1024, RK_DECODE},
        {1, 16, 16, RK_DECODE},   {2, 3072, 1024, RK_REPEAT},
        {4, 3072, 1024, RK_REPEAT}, {7, 128, 128, RK_REPEAT},
        {4, 128, 128, RK_REPEAT}, {8, 128, 128, RK_REPEAT},
        {32, 1024, 3072, RK_REPEAT}, {128, 1024, 3072, RK_REPEAT},
        {3, 1024, 1024, RK_REPEAT}, {32, 32768, 1024, RK_REPEAT},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        enum regime_kernel got = regime_select(cases[i].T, cases[i].rows, cases[i].cols);
        if (got != cases[i].want) {
            printf("SELECT FAIL T=%zu %zux%zu got=%s want=%s\n", cases[i].T,
                   cases[i].rows, cases[i].cols, regime_name(got),
                   regime_name(cases[i].want));
            fails++;
        }
    }
    printf("selector unit tests done\n");
}

/* Paired interleaved bench: variants rotated each round. */
static void bench(size_t T, size_t rows, size_t cols, int rounds) {
    uint8_t *u = malloc(rows * cols);
    int8_t *q = malloc(T * cols);
    int32_t *out = malloc(T * rows * 4);
    for (size_t i = 0; i < rows * cols; i++) u[i] = rng() % 16;
    for (size_t i = 0; i < T * cols; i++) q[i] = (int)(rng() % 255) - 127;
    int8_t *qt = malloc(T * cols);
    for (size_t t = 0; t < T; t++)
        for (size_t c = 0; c < cols; c++) qt[c * T + t] = q[t * cols + c];
    enum regime_kernel ks[] = {RK_ORACLE, RK_REPEAT, RK_BLOCKED, RK_REPEAT, RK_BLOCKED_T};
    const char *names[] = {"oracle", "repeat/decode", "blocked", "aa_repeat", "blocked_t"};
    double *times[5];
    for (int k = 0; k < 5; k++) times[k] = malloc(rounds * sizeof(double));
    volatile int64_t sink = 0;
    for (int round = 0; round < rounds; round++) {
        for (int j = 0; j < 5; j++) {
            int k = (j + round) % 5;
            double t0 = now_s();
            regime_kernel_fn(ks[k])(u, ks[k] == RK_BLOCKED_T ? qt : q, out, T, rows, cols);
            times[k][round] = now_s() - t0;
            sink += out[(round * 131) % (T * rows)];
        }
    }
    double elems = (double)T * rows * cols;
    double med[5], mn[5];
    printf("T=%zu rows=%zu cols=%zu auto=%s\n", T, rows, cols,
           regime_name(regime_select(T, rows, cols)));
    for (int k = 0; k < 5; k++) {
        med[k] = median(times[k] + 1, rounds - 1); /* drop warmup */
        mn[k] = times[k][1];
        for (int i = 2; i < rounds; i++) if (times[k][i] < mn[k]) mn[k] = times[k][i];
        printf("  %-14s med %8.3f ms %6.2f Gelem/s | min %8.3f ms %6.2f Gelem/s\n",
               names[k], med[k] * 1e3, elems / med[k] / 1e9,
               mn[k] * 1e3, elems / mn[k] / 1e9);
    }
    printf("  ratios: repeat/oracle=%.3f blocked/repeat=%.3f blocked_t/repeat=%.3f aa=%.3f sink=%lld\n",
           med[0] / med[1], med[1] / med[2], med[1] / med[4], med[1] / med[3],
           (long long)sink);
    printf("  min-ratios: repeat/oracle=%.3f blocked_t/repeat=%.3f aa=%.3f\n",
           mn[0] / mn[1], mn[1] / mn[4], mn[1] / mn[3]);
    for (int k = 0; k < 5; k++) free(times[k]);
    free(u); free(q); free(qt); free(out);
}

int main(void) {
    check_selector();
    size_t Ts[] = {1, 2, 3, 4, 7, 8, 31, 32, 128};
    for (size_t i = 0; i < sizeof Ts / sizeof *Ts; i++) {
        check_exact(Ts[i], 257, 1023, 0);   /* odd shapes */
        check_exact(Ts[i], 64, 256, 1);     /* corners */
    }
    check_exact(1, 3072, 1024, 0);
    check_exact(32, 1024, 3072, 0);
    printf("exactness done fails=%d\n", fails);

    /* dispatch overhead: empty-ish call best-of-5 */
    uint8_t u[16] = {0}; int8_t q[16] = {0}; int32_t out[16];
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now_s();
        for (int i = 0; i < 200000; i++) regime_run(u, q, out, 1, 1, 16);
        double ns = (now_s() - t0) / 200000 * 1e9;
        if (ns < best) best = ns;
    }
    printf("regime_run tiny-call best=%.2f ns/call (incl kernel)\n", best);

    bench(1, 3072, 1024, 16);
    bench(1, 1024, 3072, 16);
    bench(4, 3072, 1024, 12);
    bench(32, 3072, 1024, 8);
    bench(128, 3072, 1024, 6);
    bench(32, 1024, 3072, 8);
    bench(32, 32768, 1024, 5);
    printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS\n", fails);
    return fails ? 1 : 0;
}
