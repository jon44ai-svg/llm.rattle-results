/* Q5_K probe driver (s437): `check` dumps dequant bits + matvec outputs
 * for check.py; `bench` runs the interleaved paired bench [VM t1].
 * Synthetic data only, same LCG/generation as oracle.py. */
#define _POSIX_C_SOURCE 200809L
#include "q5k.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state;
static uint64_t next_u64(void) {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return rng_state ^ (rng_state >> 33);
}

static void gen_block(uint8_t *blk) {
    uint16_t d_bits = (uint16_t)(0x1000 + next_u64() % 0x800);
    uint16_t dmin_bits = (uint16_t)(0x0c00 + next_u64() % 0x800);
    memcpy(blk, &d_bits, 2);
    memcpy(blk + 2, &dmin_bits, 2);
    for (int i = 4; i < Q5K_BLOCK_BYTES; i++) blk[i] = (uint8_t)(next_u64() % 256);
}

static float gen_activation(void) {
    return (float)(((int)(next_u64() % 20001) - 10000) / 10000.0);
}

static uint8_t *gen_matrix(int rows, int cols, float **x_out) {
    size_t nblocks = (size_t)rows * (cols / Q5K_QK);
    uint8_t *w = malloc(nblocks * Q5K_BLOCK_BYTES);
    float *x = malloc((size_t)cols * sizeof(float));
    if (!w || !x) { fprintf(stderr, "oom\n"); exit(1); }
    for (size_t b = 0; b < nblocks; b++) gen_block(w + b * Q5K_BLOCK_BYTES);
    for (int i = 0; i < cols; i++) x[i] = gen_activation();
    *x_out = x;
    return w;
}

static int run_check(void) {
    rng_state = 0x5EED437ull;
    const int n_deq = 8192;
    uint8_t *blocks = malloc((size_t)n_deq * Q5K_BLOCK_BYTES);
    float *deq = malloc((size_t)n_deq * Q5K_QK * sizeof(float));
    if (!blocks || !deq) return 1;
    for (int b = 0; b < n_deq; b++) gen_block(blocks + (size_t)b * Q5K_BLOCK_BYTES);
    q5k_dequant_row(blocks, deq, n_deq);
    FILE *f = fopen("dequant.bin", "wb");
    if (!f) { perror("dequant.bin"); return 1; }
    fwrite(deq, sizeof(float), (size_t)n_deq * Q5K_QK, f);
    fclose(f);
    /* also dump the raw blocks so check.py need not trust regeneration */
    f = fopen("blocks.bin", "wb");
    if (!f) { perror("blocks.bin"); return 1; }
    fwrite(blocks, 1, (size_t)n_deq * Q5K_BLOCK_BYTES, f);
    fclose(f);

    const int rows = 64, cols = 1024;
    float *x;
    uint8_t *w = gen_matrix(rows, cols, &x);
    float *y_f32 = malloc(rows * sizeof(float));
    float *y_q8s = malloc(rows * sizeof(float));
    float *y_q8a = malloc(rows * sizeof(float));
    int8_t *q = malloc(cols);
    float *d_q8 = malloc((cols / Q5K_QK) * sizeof(float));
    int32_t *sub = malloc((cols / 32) * sizeof(int32_t));
    if (!y_f32 || !y_q8s || !y_q8a || !q || !d_q8 || !sub) return 1;

    int rc_ok = q5k_dispatch_matvec_f32(Q5K_TYPE_ID, w, x, y_f32, rows, cols);
    int rc_bad_type = q5k_dispatch_matvec_f32(14 /* Q6_K */, w, x, y_f32, rows, cols);
    int rc_bad_shape = q5k_dispatch_matvec_f32(Q5K_TYPE_ID, w, x, y_f32, rows, 1000);
    q5k_quantize_act(x, q, d_q8, sub, cols);
    q5k_matvec_q8(w, q, d_q8, sub, y_q8s, rows, cols, 1);
    q5k_matvec_q8(w, q, d_q8, sub, y_q8a, rows, cols, 0);

    printf("cpu_path %s\n", q5k_cpu_path());
    printf("dispatch rc_ok=%d rc_bad_type=%d rc_bad_shape=%d\n",
           rc_ok, rc_bad_type, rc_bad_shape);
    printf("q8_scalar_vs_dispatch_bitwise %s\n",
           memcmp(y_q8s, y_q8a, rows * sizeof(float)) == 0 ? "identical" : "DIFFER");
    for (int r = 0; r < rows; r++)
        printf("y %d %.9g %.9g %.9g\n", r, y_f32[r], y_q8s[r], y_q8a[r]);
    /* dump matrix + activations for the f64 oracle in check.py */
    f = fopen("matrix.bin", "wb");
    if (!f) { perror("matrix.bin"); return 1; }
    fwrite(w, 1, (size_t)rows * (cols / Q5K_QK) * Q5K_BLOCK_BYTES, f);
    fwrite(x, sizeof(float), cols, f);
    fclose(f);
    return 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void print_load(const char *when) {
    FILE *f = fopen("/proc/loadavg", "r");
    char buf[128] = "?";
    if (f) { if (!fgets(buf, sizeof buf, f)) strcpy(buf, "?"); fclose(f); }
    buf[strcspn(buf, "\n")] = 0;
    printf("loadavg %s: %s\n", when, buf);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench_shape(const char *name, int rows, int cols, int passes,
                        int rounds) {
    rng_state = 0xBEEF0000ull + (uint64_t)rows;
    float *x;
    uint8_t *w = gen_matrix(rows, cols, &x);
    float *y[3];
    for (int v = 0; v < 3; v++) y[v] = malloc(rows * sizeof(float));
    int8_t *q = malloc(cols);
    float *d_q8 = malloc((cols / Q5K_QK) * sizeof(float));
    int32_t *sub = malloc((cols / 32) * sizeof(int32_t));
    if (!y[0] || !y[1] || !y[2] || !q || !d_q8 || !sub) exit(1);
    q5k_quantize_act(x, q, d_q8, sub, cols); /* once per token, not timed */

    const char *names[3] = {"f32-scalar", "q8-scalar", "q8-dispatch"};
    double *rates[3];
    for (int v = 0; v < 3; v++) rates[v] = malloc(rounds * sizeof(double));
    double elem = (double)rows * cols;

    printf("shape %s rows=%d cols=%d packed=%.1f MiB passes/round=%d rounds=%d\n",
           name, rows, cols,
           (double)rows * (cols / Q5K_QK) * Q5K_BLOCK_BYTES / 1048576.0,
           passes, rounds);
    print_load("before");
    for (int round = 0; round < rounds; round++) {
        for (int v = 0; v < 3; v++) {
            double t0 = now_s();
            for (int p = 0; p < passes; p++) {
                if (v == 0) q5k_matvec_f32(w, x, y[v], rows, cols);
                else q5k_matvec_q8(w, q, d_q8, sub, y[v], rows, cols, v == 1);
            }
            double dt = now_s() - t0;
            rates[v][round] = elem * passes / dt / 1e9;
        }
    }
    print_load("after");
    for (int v = 0; v < 3; v++) {
        qsort(rates[v], rounds, sizeof(double), cmp_double);
        double med = rates[v][rounds / 2];
        double checksum = 0;
        for (int r = 0; r < rows; r++) checksum += y[v][r];
        printf("%s %s median %.3f Gelem/s (min %.3f max %.3f) "
               "packed-equiv %.2f GB/s checksum %.6f\n",
               name, names[v], med, rates[v][0], rates[v][rounds - 1],
               med * Q5K_BLOCK_BYTES / Q5K_QK, checksum);
    }
    printf("%s q8 scalar-vs-dispatch bitwise %s\n", name,
           memcmp(y[1], y[2], rows * sizeof(float)) == 0 ? "identical" : "DIFFER");
    double num = 0, den = 0, maxabs = 0;
    for (int r = 0; r < rows; r++) {
        double e = (double)y[1][r] - y[0][r];
        num += e * e; den += (double)y[0][r] * y[0][r];
        if (fabs(e) > maxabs) maxabs = fabs(e);
    }
    printf("%s q8-vs-f32 rms-rel %.5f max-abs %.5f\n", name,
           sqrt(num / den), maxabs);
    free(w); free(x); free(q); free(d_q8); free(sub);
    for (int v = 0; v < 3; v++) { free(y[v]); free(rates[v]); }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s check|bench\n", argv[0]); return 2; }
    if (strcmp(argv[1], "check") == 0) return run_check();
    if (strcmp(argv[1], "bench") == 0) {
        printf("cpu_path %s\n", q5k_cpu_path());
        bench_shape("cache", 2048, 1024, 10, 9);
        bench_shape("stream", 65536, 1024, 1, 7);
        return 0;
    }
    fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
