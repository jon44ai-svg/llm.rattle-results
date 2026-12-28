// s477 decode embedding row cache probe [VM t1]
// Replicates embed_any Q6_K repack path (engine-v19-kvauto-decode2
// engine.rt:6056 extract_q6_wc + dequant) at reduced rows=65536
// (rep.c 64 MiB, 4x L3; stride/layout exact, labelled model).
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 65536
#define H 1024
#define BLOCKS 4
#define GROUPS (ROWS / 32)
#define SLOTS 64
#define ROUNDS 15
#define ITERS 5000

static int8_t *rep_c;    // GROUPS*BLOCKS*256*32
static float *rep_d;     // GROUPS*BLOCKS*32
static int8_t *rep_sc;   // GROUPS*BLOCKS*16*32
static float cache_rows[SLOTS][H];
static int cache_tag[SLOTS];
static volatile double sink;

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t xr(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x; return x;
}

// Verbatim transcription of embed_any rep_kind==2 branch.
static void embed_cur(int tok, float *x) {
    int rg = tok / 32, lane = tok % 32;
    int8_t wc[256];
    for (int b = 0; b < BLOCKS; b++) {
        int c_base = (rg * BLOCKS + b) * 256 * 32 + lane;
        for (int pos = 0; pos < 256; pos++)
            wc[pos] = rep_c[c_base + pos * 32];
        float d = rep_d[(rg * BLOCKS + b) * 32 + lane];
        for (int pos = 0; pos < 256; pos++) {
            float scale = (float)rep_sc[((rg * BLOCKS + b) * 16 + pos / 16) * 32 + lane];
            x[b * 256 + pos] = d * scale * (float)wc[pos];
        }
    }
}

// Direct-mapped cache candidate: hit = tag + memcpy; miss = cur + fill.
static void embed_cached(int tok, float *x) {
    int s = tok & (SLOTS - 1);
    if (cache_tag[s] == tok) {
        memcpy(x, cache_rows[s], H * sizeof(float));
    } else {
        embed_cur(tok, x);
        memcpy(cache_rows[s], x, H * sizeof(float));
        cache_tag[s] = tok;
    }
}

static double cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static int exactness(void) {
    static float a[H], b[H];
    int fails = 0, checks = 0;
    for (int s = 0; s < SLOTS; s++) cache_tag[s] = -1;
    // fill, hit, collide (tok+64 same slot), evict, refill, boundaries
    int toks[] = {0, 1, 31, 32, 63, 64, 128, 12345, 12345 + 64,
                  65535, 40000, 40000, 7, 7 + 64 * 100, 7};
    for (unsigned i = 0; i < sizeof(toks) / sizeof(int); i++) {
        embed_cur(toks[i], a);
        embed_cached(toks[i], b); checks++;
        if (memcmp(a, b, sizeof(a))) { fails++; printf("FAIL first tok=%d\n", toks[i]); }
        embed_cached(toks[i], b); checks++;  // guaranteed hit now
        if (memcmp(a, b, sizeof(a))) { fails++; printf("FAIL hit tok=%d\n", toks[i]); }
        // wrong-row guard: a different token in same slot must not
        // return this row
        int other = toks[i] + SLOTS;
        if (other < ROWS) {
            embed_cur(other, a);
            embed_cached(other, b); checks++;
            if (memcmp(a, b, sizeof(a))) { fails++; printf("FAIL collide tok=%d\n", other); }
        }
    }
    printf("exactness checks=%d fails=%d %s\n", checks, fails,
           fails ? "FAIL" : "PASS");
    return fails;
}

enum { V_CUR, V_CURAA, V_HOT, V_HIT, V_MISSFILL, NV };
static const char *vname[NV] = {"cur", "curAA", "curhot", "hit", "missfill"};
static int seq_cur[ITERS], seq_aa[ITERS], seq_miss[ITERS], seq_hit[ITERS];

static double run_variant(int v, float *x) {
    double t0 = cpu_ns();
    double acc = 0;
    for (int i = 0; i < ITERS; i++) {
        switch (v) {
        case V_CUR: embed_cur(seq_cur[i], x); break;
        case V_CURAA: embed_cur(seq_aa[i], x); break;
        case V_HOT: embed_cur(4242, x); break;
        case V_HIT: embed_cached(seq_hit[i], x); break;
        case V_MISSFILL: embed_cached(seq_miss[i], x); break;
        }
        acc += x[i & 1023];
    }
    double dt = cpu_ns() - t0;
    sink += acc;
    return dt / ITERS / 1000.0;  // us/op
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    double tmp[64]; memcpy(tmp, v, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_d);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

int main(void) {
    rep_c = malloc((size_t)GROUPS * BLOCKS * 256 * 32);
    rep_d = malloc((size_t)GROUPS * BLOCKS * 32 * sizeof(float));
    rep_sc = malloc((size_t)GROUPS * BLOCKS * 16 * 32);
    if (!rep_c || !rep_d || !rep_sc) { printf("alloc fail\n"); return 1; }
    for (size_t i = 0; i < (size_t)GROUPS * BLOCKS * 256 * 32; i++)
        rep_c[i] = (int8_t)(xr() & 63) - 32;
    for (size_t i = 0; i < (size_t)GROUPS * BLOCKS * 32; i++)
        rep_d[i] = 0.001f * (1 + (xr() & 15));
    for (size_t i = 0; i < (size_t)GROUPS * BLOCKS * 16 * 32; i++)
        rep_sc[i] = (int8_t)(xr() & 31);
    for (int i = 0; i < ITERS; i++) {
        seq_cur[i] = xr() % ROWS;
        seq_aa[i] = xr() % ROWS;
        seq_miss[i] = xr() % ROWS;
    }
    // hit sequence: SLOTS distinct-slot tokens, rotating
    static float x[H];
    for (int s = 0; s < SLOTS; s++) cache_tag[s] = -1;
    for (int s = 0; s < SLOTS; s++) embed_cached(1000 + s, x);
    for (int i = 0; i < ITERS; i++) seq_hit[i] = 1000 + (i % SLOTS);

    if (exactness()) return 1;
    // re-warm hit slots after exactness evictions
    for (int s = 0; s < SLOTS; s++) embed_cached(1000 + s, x);

    double res[NV][ROUNDS];
    for (int r = 0; r < ROUNDS; r++) {
        for (int k = 0; k < NV; k++) {
            int v = (k + r) % NV;  // rotate order
            if (v == V_HIT)
                for (int s = 0; s < SLOTS; s++) embed_cached(1000 + s, x);
            if (v == V_MISSFILL)
                for (int s = 0; s < SLOTS; s++) cache_tag[s] = -1;
            res[v][r] = run_variant(v, x);
        }
        printf("round %d", r + 1);
        for (int v = 0; v < NV; v++) printf(" %s=%.3f", vname[v], res[v][r]);
        printf(" us/op\n"); fflush(stdout);
    }
    for (int v = 0; v < NV; v++) {
        double lo = res[v][0], hi = res[v][0];
        for (int r = 0; r < ROUNDS; r++) {
            if (res[v][r] < lo) lo = res[v][r];
            if (res[v][r] > hi) hi = res[v][r];
        }
        printf("[VM t1] %s median=%.3f us/op range=[%.3f,%.3f]\n",
               vname[v], median(res[v], ROUNDS), lo, hi);
    }
    for (int v = 1; v < NV; v++) {
        double ratio[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) ratio[r] = res[v][r] / res[V_CUR][r];
        double lo = ratio[0], hi = ratio[0];
        for (int r = 0; r < ROUNDS; r++) {
            if (ratio[r] < lo) lo = ratio[r];
            if (ratio[r] > hi) hi = ratio[r];
        }
        printf("[VM t1] paired %s/cur median=%.4f range=[%.4f,%.4f]\n",
               vname[v], median(ratio, ROUNDS), lo, hi);
    }
    printf("sink=%f\n", sink);
    return 0;
}
