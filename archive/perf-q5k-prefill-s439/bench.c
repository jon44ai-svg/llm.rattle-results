/* s439 bench: exactness gate first (memcmp vs T x s437 matvec),
 * then interleaved paired timing [VM t1] (run under taskset -c 0).
 * Synthetic deterministic data only, no downloads. */
#define _POSIX_C_SOURCE 200809L
#include "matmat.h"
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
    int rows, cols, tokens;
    uint8_t *w;
    float *x;          /* [T][cols] */
    int8_t *q;         /* [T][cols] */
    float *d_q8;       /* [T][nb] */
    int32_t *sub;      /* [T][nb*8] */
    float *y_base, *y_cand;
} Shape;

static void shape_init(Shape *s, int rows, int cols, int tokens,
                       uint32_t seed) {
    s->rows = rows; s->cols = cols; s->tokens = tokens;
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
    s->x = malloc(sizeof(float) * (size_t)tokens * cols);
    for (size_t i = 0; i < (size_t)tokens * cols; i++) s->x[i] = lcg_f32();
    s->q = malloc((size_t)tokens * cols);
    s->d_q8 = malloc(sizeof(float) * (size_t)tokens * nb);
    s->sub = malloc(sizeof(int32_t) * (size_t)tokens * nb * 8);
    for (int t = 0; t < tokens; t++)
        q5k_quantize_act(s->x + (size_t)t * cols, s->q + (size_t)t * cols,
                         s->d_q8 + (size_t)t * nb, s->sub + (size_t)t * nb * 8,
                         cols);
    s->y_base = malloc(sizeof(float) * (size_t)tokens * rows);
    s->y_cand = malloc(sizeof(float) * (size_t)tokens * rows);
}

static void shape_free(Shape *s) {
    free(s->w); free(s->x); free(s->q); free(s->d_q8); free(s->sub);
    free(s->y_base); free(s->y_cand);
}

static void run_base(const Shape *s, float *y) {
    const int nb = s->cols / Q5K_QK;
    for (int t = 0; t < s->tokens; t++)
        q5k_matvec_q8(s->w, s->q + (size_t)t * s->cols,
                      s->d_q8 + (size_t)t * nb, s->sub + (size_t)t * nb * 8,
                      y + (size_t)t * s->rows, s->rows, s->cols, 0);
}

static const int TILES[4] = {1, 4, 8, 16};

/* Returns 0 iff every tile memcmp-identical to base. */
static int check_exact(const Shape *s, const char *name) {
    run_base(s, s->y_base);
    int rc = 0;
    for (int i = 0; i < 4; i++) {
        memset(s->y_cand, 0xa5, sizeof(float) * (size_t)s->tokens * s->rows);
        q5k_matmat_q8(s->w, s->q, s->d_q8, s->sub, s->y_cand, s->rows,
                      s->cols, s->tokens, TILES[i]);
        int same = memcmp(s->y_base, s->y_cand,
                          sizeof(float) * (size_t)s->tokens * s->rows) == 0;
        printf("exact %-28s tile%-2d %s\n", name, TILES[i],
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

#define NVAR 5 /* base, tile1, tile4, tile8, tile16 */
static const char *VAR_NAMES[NVAR] = {"base", "tile1", "tile4", "tile8",
                                      "tile16"};

static void bench_shape(const Shape *s, const char *name, int reps,
                        int rounds) {
    const double elem = (double)s->rows * s->cols * s->tokens;
    double gelem[NVAR][32], ratio[NVAR][32];
    double sink = 0.0;
    /* warmup */
    run_base(s, s->y_cand);
    q5k_matmat_q8(s->w, s->q, s->d_q8, s->sub, s->y_cand, s->rows, s->cols,
                  s->tokens, 8);
    for (int round = 0; round < rounds; round++) {
        double tsec[NVAR];
        for (int k = 0; k < NVAR; k++) {
            const int v = (k + round) % NVAR; /* rotate order */
            double t0 = now_s();
            for (int rep = 0; rep < reps; rep++) {
                if (v == 0)
                    run_base(s, s->y_cand);
                else
                    q5k_matmat_q8(s->w, s->q, s->d_q8, s->sub, s->y_cand,
                                  s->rows, s->cols, s->tokens, TILES[v - 1]);
            }
            tsec[v] = now_s() - t0;
            sink += s->y_cand[(round * 131 + v) % (s->tokens * s->rows)];
        }
        for (int v = 0; v < NVAR; v++) {
            gelem[v][round] = elem * reps / tsec[v] / 1e9;
            ratio[v][round] = tsec[0] / tsec[v];
        }
    }
    printf("bench %s rows=%d cols=%d T=%d reps=%d rounds=%d [VM t1]\n",
           name, s->rows, s->cols, s->tokens, reps, rounds);
    for (int v = 0; v < NVAR; v++) {
        double g[32], r[32];
        memcpy(g, gelem[v], sizeof(double) * rounds);
        memcpy(r, ratio[v], sizeof(double) * rounds);
        double rmin = r[0], rmax = r[0];
        for (int i = 1; i < rounds; i++) {
            if (r[i] < rmin) rmin = r[i];
            if (r[i] > rmax) rmax = r[i];
        }
        printf("  %-7s median %7.3f Gelem/s  paired-vs-base median %.3f "
               "[%.3f..%.3f]\n",
               VAR_NAMES[v], median(g, rounds), median(r, rounds), rmin,
               rmax);
    }
    printf("  sink %.6f\n", sink);
}

static void print_loadavg(const char *when) {
    FILE *f = fopen("/proc/loadavg", "r");
    char buf[128] = "?";
    if (f) {
        if (!fgets(buf, sizeof buf, f)) strcpy(buf, "?");
        fclose(f);
    }
    printf("loadavg %s: %s", when, buf);
    if (buf[strlen(buf) - 1] != '\n') printf("\n");
}

int main(void) {
    printf("cpu_path %s\n", q5k_cpu_path());
    print_loadavg("before");

    Shape odd, main_s, wide, small_t, rms_s;
    shape_init(&odd, 37, 512, 13, 439001u);
    shape_init(&main_s, 1024, 1024, 128, 439002u);
    shape_init(&wide, 3072, 1024, 128, 439003u);
    shape_init(&small_t, 1024, 1024, 32, 439004u);
    shape_init(&rms_s, 64, 1024, 8, 439005u);

    int rc = 0;
    rc |= check_exact(&odd, "odd 37x512 T=13");
    rc |= check_exact(&main_s, "main 1024x1024 T=128");
    rc |= check_exact(&wide, "wide 3072x1024 T=128");
    rc |= check_exact(&small_t, "smallT 1024x1024 T=32");
    if (rc) {
        printf("EXACTNESS GATE FAILED - not timing\n");
        return 1;
    }
    printf("exactness gate: PASS (all tiles, all shapes)\n");

    /* RMS vs f32 dequant matvec (H6 sanity). */
    {
        float *y_f32 = malloc(sizeof(float) * 8 * 64);
        for (int t = 0; t < 8; t++)
            q5k_matvec_f32(rms_s.w, rms_s.x + (size_t)t * 1024, y_f32 + t * 64,
                           64, 1024);
        q5k_matmat_q8(rms_s.w, rms_s.q, rms_s.d_q8, rms_s.sub, rms_s.y_cand,
                      64, 1024, 8, 8);
        double num = 0, den = 0;
        for (int i = 0; i < 8 * 64; i++) {
            double d = rms_s.y_cand[i] - y_f32[i];
            num += d * d;
            den += (double)y_f32[i] * y_f32[i];
        }
        printf("rms rel err vs f32 matvec (64x1024 T=8 tile8): %.6f\n",
               sqrt(num / den));
        free(y_f32);
    }

    bench_shape(&main_s, "main", 4, 9);
    bench_shape(&wide, "wide", 2, 9);
    bench_shape(&small_t, "smallT", 8, 9);
    print_loadavg("after");

    shape_free(&odd); shape_free(&main_s); shape_free(&wide);
    shape_free(&small_t); shape_free(&rms_s);
    return 0;
}
