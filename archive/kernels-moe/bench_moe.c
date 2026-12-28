/* s113 MoE probe driver: `check` dumps correctness values for
 * check.py; `bench` runs the [VM t1] paired bench. Synthetic
 * weights only (case.bin from oracle.py, or LCG-generated here). */
#define _POSIX_C_SOURCE 200809L
#include "moe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *msg) {
    fprintf(stderr, "FAIL %s\n", msg);
    exit(1);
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
    return v[n / 2];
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

/* ---------------- check mode ---------------- */

static uint8_t *read_all(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die(path);
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(*len);
    if (!buf || fread(buf, 1, *len, f) != (size_t)*len) die("read");
    fclose(f);
    return buf;
}

typedef struct {
    const uint8_t *p;
} Cursor;

static int cur_i32(Cursor *c) {
    int v;
    memcpy(&v, c->p, 4);
    c->p += 4;
    return v;
}

static float cur_f32(Cursor *c) {
    float v;
    memcpy(&v, c->p, 4);
    c->p += 4;
    return v;
}

static MoeTensor cur_tensor(Cursor *c, int rows, int cols) {
    MoeTensor t;
    t.type_id = cur_i32(c);
    t.rows = rows;
    t.cols = cols;
    int elems, bytes;
    if (moe_type_block(t.type_id, &elems, &bytes) != MOE_OK)
        die("case tensor type");
    t.data = c->p;
    c->p += (size_t)rows * cols / elems * bytes;
    return t;
}

static MoeExpert cur_expert(Cursor *c, int hidden, int inter) {
    MoeExpert e;
    e.gate = cur_tensor(c, inter, hidden);
    e.up = cur_tensor(c, inter, hidden);
    e.down = cur_tensor(c, hidden, inter);
    return e;
}

static int run_check(void) {
    /* Dequant dumps for the gguf-py bit gate. */
    const int types[4] = {8, 12, 13, 14};
    for (int ti = 0; ti < 4; ti++) {
        char in_path[64], out_path[64];
        snprintf(in_path, sizeof in_path, "deq_%d.bin", types[ti]);
        snprintf(out_path, sizeof out_path, "deq_%d.out.bin", types[ti]);
        long len;
        uint8_t *raw = read_all(in_path, &len);
        int elems, bytes;
        moe_type_block(types[ti], &elems, &bytes);
        int n_blocks = (int)(len / bytes);
        float *y = malloc((size_t)n_blocks * elems * sizeof(float));
        if (moe_dequant_row(types[ti], raw, y, n_blocks) != MOE_OK)
            die("dequant rc");
        FILE *f = fopen(out_path, "wb");
        if (!f || fwrite(y, sizeof(float), (size_t)n_blocks * elems, f) !=
                      (size_t)n_blocks * elems)
            die("dequant write");
        fclose(f);
        printf("dequant type %d blocks %d\n", types[ti], n_blocks);
        free(y);
        free(raw);
    }

    long len;
    uint8_t *raw = read_all("case.bin", &len);
    Cursor c = {raw};
    int E = cur_i32(&c), k = cur_i32(&c);
    int hidden = cur_i32(&c), inter = cur_i32(&c);
    int has_shared = cur_i32(&c);
    float *logits = malloc(E * sizeof(float));
    for (int i = 0; i < E; i++) logits[i] = cur_f32(&c);
    float shared_logit = cur_f32(&c);
    float *x = malloc(hidden * sizeof(float));
    for (int i = 0; i < hidden; i++) x[i] = cur_f32(&c);
    MoeExpert *experts = malloc(E * sizeof(MoeExpert));
    for (int i = 0; i < E; i++) experts[i] = cur_expert(&c, hidden, inter);
    MoeExpert shared = cur_expert(&c, hidden, inter);
    if (c.p != raw + len) die("case.bin trailing bytes");

    MoeWorkspace ws;
    ws.probs = malloc(E * sizeof(float));
    ws.ids = malloc(k * sizeof(int));
    ws.weights = malloc(k * sizeof(float));
    ws.gate = malloc(inter * sizeof(float));
    ws.up = malloc(inter * sizeof(float));
    ws.act = malloc(inter * sizeof(float));
    ws.expert_out = malloc(hidden * sizeof(float));

    float *y = malloc(hidden * sizeof(float));
    float *y_dense = malloc(hidden * sizeof(float));
    int rc = moe_forward(x, hidden, inter, logits, E, k, experts,
                         has_shared ? &shared : NULL, shared_logit, 0,
                         &ws, y);
    if (rc != MOE_OK) die("forward rc");
    /* ws.ids/weights were sorted ascending inside forward; print
     * as-is, check.py compares as a mapping. */
    printf("route");
    for (int t = 0; t < k; t++) printf(" %d:%.9g", ws.ids[t], ws.weights[t]);
    printf("\nshared_gate %.9g\n", moe_sigmoid(shared_logit));
    rc = moe_forward(x, hidden, inter, logits, E, k, experts,
                     has_shared ? &shared : NULL, shared_logit, 1, &ws,
                     y_dense);
    if (rc != MOE_OK) die("dense rc");
    double max_diff = 0;
    for (int i = 0; i < hidden; i++) {
        double d = fabs((double)y[i] - y_dense[i]);
        if (d > max_diff) max_diff = d;
        printf("y %d %.9g\n", i, y[i]);
    }
    printf("routed_vs_dense_max_abs_diff %.9g\n", max_diff);

    /* Mixed-type expert: gate Q4_K (expert 0), up Q5_K (expert 1),
     * down Q8_0 (expert 3) at the case shape. */
    MoeExpert mixed = {experts[0].gate, experts[1].up, experts[3].down};
    float *ym = malloc(hidden * sizeof(float));
    rc = moe_expert_forward(&mixed, x, hidden, inter, ws.gate, ws.up,
                            ws.act, ym);
    printf("mixed_rc %d\n", rc);
    for (int i = 0; i < hidden; i++) printf("ym %d %.9g\n", i, ym[i]);

    /* Crafted ties: three equal top logits, k=2 -> ids 0,1. */
    float tie_logits[5] = {1.0f, 1.0f, 1.0f, 0.0f, -1.0f};
    float probs[5], tw[2];
    int tids[2];
    rc = moe_route(tie_logits, 5, 2, probs, tids, tw);
    printf("tie rc %d ids %d %d weights %.9g %.9g\n", rc, tids[0],
           tids[1], tw[0], tw[1]);

    /* Guards. */
    float dummy_x[1024] = {0}, dummy_y[512];
    MoeTensor bad_type = {2, experts[0].gate.data, 512, 1024};
    printf("guard unknown_type rc %d\n",
           moe_matvec(&bad_type, dummy_x, dummy_y));
    MoeTensor bad_shape_k = {12, experts[0].gate.data, 4, 1000};
    printf("guard bad_shape_q4k rc %d\n",
           moe_matvec(&bad_shape_k, dummy_x, dummy_y));
    MoeTensor bad_shape_q8 = {8, experts[3].gate.data, 4, 100};
    printf("guard bad_shape_q8 rc %d\n",
           moe_matvec(&bad_shape_q8, dummy_x, dummy_y));
    printf("guard k_zero rc %d\n",
           moe_route(logits, E, 0, ws.probs, ws.ids, ws.weights));
    printf("guard k_too_big rc %d\n",
           moe_route(logits, E, E + 1, ws.probs, ws.ids, ws.weights));
    MoeExpert bad_dim = experts[0];
    bad_dim.down.rows = hidden + 1;
    printf("guard bad_dim rc %d\n",
           moe_expert_forward(&bad_dim, x, hidden, inter, ws.gate,
                              ws.up, ws.act, ym));
    printf("check done\n");
    return 0;
}

/* ---------------- bench mode ---------------- */

static uint64_t lcg_state;
static uint8_t lcg_byte(void) {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint8_t)((lcg_state ^ (lcg_state >> 33)) >> 24);
}

/* Synthetic packed tensor, scale fields pinned like oracle.py. */
static uint8_t *make_tensor(int type_id, int rows, int cols) {
    int elems, bytes;
    moe_type_block(type_id, &elems, &bytes);
    size_t n_blocks = (size_t)rows * cols / elems;
    uint8_t *buf = malloc(n_blocks * bytes);
    if (!buf) die("oom");
    for (size_t i = 0; i < n_blocks * bytes; i++) buf[i] = lcg_byte();
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = buf + b * bytes;
        /* f16 bit patterns near oracle.py's pinned scales. */
        if (type_id == 8) {
            uint16_t h = 0x14c0; /* ~0.00146 */
            memcpy(blk, &h, 2);
        } else if (type_id == 12) {
            uint16_t h = 0x1080; /* ~0.00049 */
            memcpy(blk, &h, 2);
            memcpy(blk + 2, &h, 2);
        } else if (type_id == 13) {
            uint16_t h = 0x0c80; /* ~0.00024 */
            memcpy(blk, &h, 2);
            memcpy(blk + 2, &h, 2);
        } else if (type_id == 14) {
            for (int j = 0; j < 16; j++)
                blk[192 + j] = (uint8_t)(int8_t)((int)(lcg_byte() % 7) - 3);
            uint16_t h = 0x1a40; /* ~0.00195 */
            memcpy(blk + 208, &h, 2);
        }
    }
    return buf;
}

static MoeExpert make_expert(int type_id, int hidden, int inter) {
    MoeExpert e;
    e.gate = (MoeTensor){type_id, make_tensor(type_id, inter, hidden),
                         inter, hidden};
    e.up = (MoeTensor){type_id, make_tensor(type_id, inter, hidden),
                       inter, hidden};
    e.down = (MoeTensor){type_id, make_tensor(type_id, hidden, inter),
                         hidden, inter};
    return e;
}

static int run_bench(void) {
    lcg_state = 0x113113113ULL;
    print_loadavg("before");

    /* Per-type expert matvec, 512x1024 cache-resident. */
    const int types[4] = {12, 13, 14, 8};
    const char *names[4] = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"};
    float *x1024 = malloc(1024 * sizeof(float));
    float *y512 = malloc(512 * sizeof(float));
    for (int i = 0; i < 1024; i++)
        x1024[i] = ((int)(lcg_byte() % 200) - 100) / 100.0f;
    for (int ti = 0; ti < 4; ti++) {
        MoeTensor w = {types[ti], make_tensor(types[ti], 512, 1024),
                       512, 1024};
        double rates[7];
        double checksum = 0;
        for (int round = 0; round < 7; round++) {
            double t0 = now_s();
            for (int p = 0; p < 20; p++) {
                if (moe_matvec(&w, x1024, y512) != MOE_OK) die("matvec");
                checksum += y512[round];
            }
            double dt = now_s() - t0;
            rates[round] = 20.0 * 512 * 1024 / dt / 1e9;
        }
        printf("matvec %s 512x1024 median %.3f Gelem/s checksum %.6f\n",
               names[ti], median(rates, 7), checksum);
        free((void *)w.data);
    }

    /* Routing only, E=256 k=8. */
    {
        float logits[256], probs[256], weights[8];
        int ids[8];
        for (int i = 0; i < 256; i++)
            logits[i] = ((int)(lcg_byte() % 400) - 200) / 50.0f;
        double rates[7];
        long checksum = 0;
        for (int round = 0; round < 7; round++) {
            double t0 = now_s();
            for (int p = 0; p < 20000; p++) {
                logits[p % 256] += 0.001f; /* defeat loop invariance */
                if (moe_route(logits, 256, 8, probs, ids, weights) != MOE_OK)
                    die("route");
                checksum += ids[0];
            }
            rates[round] = (now_s() - t0) / 20000 * 1e6;
        }
        printf("route E=256 k=8 median %.3f us/token checksum %ld\n",
               median(rates, 7), checksum);
    }

    /* MoE token: E=64 k=8 hidden=1024 inter=512 Q4_K. */
    const int E = 64, k = 8, hidden = 1024, inter = 512;
    MoeExpert *experts = malloc(E * sizeof(MoeExpert));
    for (int i = 0; i < E; i++) experts[i] = make_expert(12, hidden, inter);
    MoeExpert shared = make_expert(12, hidden, inter);
    float *logits = malloc(E * sizeof(float));
    for (int i = 0; i < E; i++)
        logits[i] = ((int)(lcg_byte() % 400) - 200) / 50.0f;
    MoeWorkspace ws;
    ws.probs = malloc(E * sizeof(float));
    ws.ids = malloc(k * sizeof(int));
    ws.weights = malloc(k * sizeof(float));
    ws.gate = malloc(inter * sizeof(float));
    ws.up = malloc(inter * sizeof(float));
    ws.act = malloc(inter * sizeof(float));
    ws.expert_out = malloc(hidden * sizeof(float));
    float *y = malloc(hidden * sizeof(float));
    float *y_dense = malloc(hidden * sizeof(float));

    if (moe_forward(x1024, hidden, inter, logits, E, k, experts, NULL,
                    0.0f, 0, &ws, y) != MOE_OK)
        die("routed");
    if (moe_forward(x1024, hidden, inter, logits, E, k, experts, NULL,
                    0.0f, 1, &ws, y_dense) != MOE_OK)
        die("dense");
    double max_diff = 0, ysum = 0;
    for (int i = 0; i < hidden; i++) {
        double d = fabs((double)y[i] - y_dense[i]);
        if (d > max_diff) max_diff = d;
        ysum += y[i];
    }
    printf("moe E=64 k=8 hidden=1024 inter=512 Q4_K routed_vs_dense "
           "max_abs_diff %.9g ysum %.6f\n", max_diff, ysum);

    double routed_ms[7], shared_ms[7], dense_ms[7];
    double checksum = 0;
    for (int round = 0; round < 7; round++) {
        double t0 = now_s();
        for (int p = 0; p < 8; p++) {
            moe_forward(x1024, hidden, inter, logits, E, k, experts,
                        NULL, 0.0f, 0, &ws, y);
            checksum += y[round];
        }
        routed_ms[round] = (now_s() - t0) / 8 * 1e3;
        t0 = now_s();
        for (int p = 0; p < 8; p++) {
            moe_forward(x1024, hidden, inter, logits, E, k, experts,
                        &shared, 0.3f, 0, &ws, y);
            checksum += y[round];
        }
        shared_ms[round] = (now_s() - t0) / 8 * 1e3;
        t0 = now_s();
        moe_forward(x1024, hidden, inter, logits, E, k, experts, NULL,
                    0.0f, 1, &ws, y);
        checksum += y[round];
        dense_ms[round] = (now_s() - t0) * 1e3;
        printf("round %d routed %.3f ms shared %.3f ms dense %.3f ms\n",
               round, routed_ms[round], shared_ms[round], dense_ms[round]);
    }
    double r = median(routed_ms, 7), s = median(shared_ms, 7),
           d = median(dense_ms, 7);
    printf("moe token median routed %.3f ms routed+shared %.3f ms "
           "dense %.3f ms\n", r, s, d);
    printf("moe dense/routed %.2fx shared overhead %.1f%% checksum %.6f\n",
           d / r, (s / r - 1) * 100, checksum);
    print_loadavg("after");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "check") == 0) return run_check();
    if (argc == 2 && strcmp(argv[1], "bench") == 0) return run_bench();
    fprintf(stderr, "usage: %s check|bench\n", argv[0]);
    return 2;
}
