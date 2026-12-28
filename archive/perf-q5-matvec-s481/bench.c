/* s481 bench: exactness gate first (memcmp vs s437 matvec), then
 * interleaved paired timing [VM t1] (run under taskset -c 0).
 * Synthetic deterministic data only, no downloads. */
#define _POSIX_C_SOURCE 200809L
#include "cand.h"
#include "q5k.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t lcg_state;
static uint32_t lcg(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
static float lcg_f32(void) { /* [-1, 1) */
    return (float)(lcg() >> 8) / 8388608.0f - 1.0f;
}

/* f16 encode for the small positive normals used here. */
static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint32_t exp = ((bits >> 23) & 0xffu) - 112u;
    return (uint16_t)((exp << 10) | ((bits >> 13) & 0x3ffu));
}

typedef struct {
    int rows, cols;
    uint8_t *w;
    float *x;
    int8_t *q;
    float *d_q8;
    int32_t *sub;
    float *y_base, *y_cand;
} Shape;

static void shape_init(Shape *s, int rows, int cols, uint32_t seed) {
    s->rows = rows; s->cols = cols;
    const int nb = cols / Q5K_QK;
    lcg_state = seed;
    s->w = malloc((size_t)rows * nb * Q5K_BLOCK_BYTES);
    for (size_t i = 0; i < (size_t)rows * nb * Q5K_BLOCK_BYTES; i++)
        s->w[i] = (uint8_t)(lcg() >> 24);
    for (int i = 0; i < rows * nb; i++) { /* sane d/dmin like s437 */
        uint8_t *blk = s->w + (size_t)i * Q5K_BLOCK_BYTES;
        uint16_t d = f32_to_f16(0.0005f + 0.0015f * (lcg_f32() * 0.5f + 0.5f));
        uint16_t dm = f32_to_f16(0.0005f + 0.0015f * (lcg_f32() * 0.5f + 0.5f));
        memcpy(blk, &d, 2);
        memcpy(blk + 2, &dm, 2);
    }
    s->x = malloc(sizeof(float) * (size_t)cols);
    for (int i = 0; i < cols; i++) s->x[i] = lcg_f32();
    s->q = malloc((size_t)cols);
    s->d_q8 = malloc(sizeof(float) * (size_t)nb);
    s->sub = malloc(sizeof(int32_t) * (size_t)nb * 8);
    q5k_quantize_act(s->x, s->q, s->d_q8, s->sub, cols);
    s->y_base = malloc(sizeof(float) * (size_t)rows);
    s->y_cand = malloc(sizeof(float) * (size_t)rows);
}

static void shape_free(Shape *s) {
    free(s->w); free(s->x); free(s->q); free(s->d_q8); free(s->sub);
    free(s->y_base); free(s->y_cand);
}

static const int WIDTHS[3] = {1, 2, 4};

/* Returns 0 iff every width memcmp-identical to base. */
static int check_exact(const Shape *s, const char *name) {
    q5k_matvec_q8(s->w, s->q, s->d_q8, s->sub, s->y_base, s->rows, s->cols, 0);
    int rc = 0;
    for (int i = 0; i < 3; i++) {
        memset(s->y_cand, 0xa5, sizeof(float) * (size_t)s->rows);
        q5k_matvec_cand(s->w, s->q, s->d_q8, s->sub, s->y_cand, s->rows,
                        s->cols, WIDTHS[i]);
        int same = memcmp(s->y_base, s->y_cand,
                          sizeof(float) * (size_t)s->rows) == 0;
        printf("exact %-24s r%d %s\n", name, WIDTHS[i],
               same ? "IDENTICAL" : "MISMATCH");
        if (!same) rc = 1;
    }
    return rc;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void print_loadavg(const char *when) {
    FILE *f = fopen("/proc/loadavg", "r");
    char buf[128] = "?";
    if (f) {
        if (!fgets(buf, sizeof buf, f)) strcpy(buf, "?");
        fclose(f);
    }
    printf("loadavg %s: %s", when, buf);
    if (buf[0] && buf[strlen(buf) - 1] != '\n') printf("\n");
}

#define NVAR 4 /* base, r1, r2, r4 */
static const char *VAR_NAMES[NVAR] = {"base", "r1", "r2", "r4"};
#define ROUNDS 11

static void run_variant(const Shape *s, int var, float *y) {
    if (var == 0)
        q5k_matvec_q8(s->w, s->q, s->d_q8, s->sub, y, s->rows, s->cols, 0);
    else
        q5k_matvec_cand(s->w, s->q, s->d_q8, s->sub, y, s->rows, s->cols,
                        WIDTHS[var - 1]);
}

static void bench_shape(const Shape *s, const char *name, int reps) {
    const double elem = (double)s->rows * s->cols;
    double gelem[NVAR][ROUNDS], ratio[NVAR][ROUNDS];
    print_loadavg("before");
    /* warmup */
    for (int v = 0; v < NVAR; v++) run_variant(s, v, s->y_cand);
    for (int round = 0; round < ROUNDS; round++) {
        double t[NVAR];
        for (int k = 0; k < NVAR; k++) {
            const int v = (k + round) % NVAR; /* rotate order per round */
            const double t0 = now_s();
            for (int rep = 0; rep < reps; rep++)
                run_variant(s, v, s->y_cand);
            t[v] = now_s() - t0;
            gelem[v][round] = elem * reps / t[v] / 1e9;
        }
        for (int v = 0; v < NVAR; v++) ratio[v][round] = t[0] / t[v];
    }
    print_loadavg("after ");
    printf("bench %-24s rows=%d cols=%d reps=%d rounds=%d [VM t1]\n",
           name, s->rows, s->cols, reps, ROUNDS);
    for (int v = 0; v < NVAR; v++) {
        double g[ROUNDS], r[ROUNDS];
        memcpy(g, gelem[v], sizeof g);
        memcpy(r, ratio[v], sizeof r);
        const double gm = median(g, ROUNDS), rm = median(r, ROUNDS);
        printf("  %-5s median %7.3f Gelem/s (%5.2f GB/s packed)  "
               "paired vs base %.4fx\n",
               VAR_NAMES[v], gm, gm * 0.6875, rm);
    }
    double sum = 0;
    for (int i = 0; i < s->rows; i++) sum += s->y_cand[i];
    printf("  checksum %.6f\n", sum);
}

int main(void) {
    printf("cpu_path %s\n", q5k_cpu_path());
    int rc = 0;

    /* Odd / tail shapes: exactness only. */
    static const struct { int rows, cols; const char *name; } odd[] = {
        {37, 512, "odd 37x512"}, {1, 256, "odd 1x256"},
        {3, 768, "odd 3x768"},   {5, 1024, "odd 5x1024"},
        {7, 256, "odd 7x256"},   {64, 1024, "small 64x1024"},
    };
    for (size_t i = 0; i < sizeof odd / sizeof odd[0]; i++) {
        Shape s;
        shape_init(&s, odd[i].rows, odd[i].cols, 0x481000u + (uint32_t)i);
        rc |= check_exact(&s, odd[i].name);
        if (odd[i].rows == 64) { /* RMS vs f32 dequant matvec (H6) */
            float *y_f32 = malloc(sizeof(float) * (size_t)s.rows);
            q5k_matvec_f32(s.w, s.x, y_f32, s.rows, s.cols);
            double num = 0, den = 0;
            for (int r = 0; r < s.rows; r++) {
                double d = (double)s.y_base[r] - y_f32[r];
                num += d * d;
                den += (double)y_f32[r] * y_f32[r];
            }
            printf("rms_rel_err vs f32 (64x1024): %.6f\n", sqrt(num / den));
            free(y_f32);
        }
        shape_free(&s);
    }

    static const struct {
        int rows, cols, reps;
        const char *name;
    } shapes[] = {
        {2048, 1024, 30, "cache 2048x1024"},
        {3072, 1024, 20, "engine-gateup 3072x1024"},
        {1024, 3072, 20, "engine-down 1024x3072"},
        {65536, 1024, 2, "stream 65536x1024"},
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        Shape s;
        shape_init(&s, shapes[i].rows, shapes[i].cols,
                   0x481100u + (uint32_t)i);
        rc |= check_exact(&s, shapes[i].name);
        if (rc) {
            printf("EXACTNESS FAILED — not timing wrong code\n");
            shape_free(&s);
            return 1;
        }
        bench_shape(&s, shapes[i].name, shapes[i].reps);
        shape_free(&s);
    }
    printf("ALL EXACT\n");
    return rc;
}
