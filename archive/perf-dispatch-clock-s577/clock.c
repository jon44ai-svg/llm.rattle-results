// s577 dispatch/quant clock removal candidate micro.
// One simulated greedy decode step of quantize work:
//   57 rmsnorm_quant calls x 4 blocks (H=1024)
//   56 quantize_input calls (wo 4 blocks + down 12 blocks, x28)
// = 676 quantize_block executions, 284 shipped Instant pairs.
// Arms differ only in clock placement; outputs memcmp'd.
// Inner modelled Instant = clock_gettime(CLOCK_MONOTONIC) pair
// (as s478); outer timing CLOCK_THREAD_CPUTIME_ID, paired rounds.
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdatomic.h>

#define LAYERS 28
#define BLOCKS_STEP 676
#define NBUF 32
#define BUFLEN 3072
#define STEPS 30
#define ROUNDS 15

static float inbuf[NBUF][BUFLEN];
typedef struct { float d; int16_t bsums[16]; int8_t qs[256]; } Q8K;
static Q8K outbuf[BLOCKS_STEP];
static Q8K refbuf[BLOCKS_STEP];

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint64_t cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// Simplified quantize_block: amax scan, scale, round/clamp, bsums.
static void quantize_block(const float *x, Q8K *o) {
    float amax = 0.0f;
    for (int i = 0; i < 256; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    o->d = d;
    for (int j = 0; j < 16; j++) {
        int s = 0;
        for (int i = 0; i < 16; i++) {
            float v = x[j * 16 + i] * inv;
            int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            o->qs[j * 16 + i] = (int8_t)q;
            s += q;
        }
        o->bsums[j] = (int16_t)s;
    }
}

enum { CUR, PERCALL, SAMPLED16, CLOCK1, CLOCK0, CLOCK0AA, NARMS };
static const char *names[NARMS] =
    {"cur", "percall", "sampled16", "clock1", "clock0", "clock0AA"};

typedef struct {
    uint64_t ns; long calls; long blocks; long sites; long pairs;
    int buf; int blk;
} St;

// One rmsnorm_quant call: 4 blocks. Clock per arm.
static void rmsnorm_call(St *st, int arm) {
    const float *x = inbuf[st->buf++ & (NBUF - 1)];
    if (arm == PERCALL) {
        uint64_t t = mono_ns(); st->pairs++;
        for (int b = 0; b < 4; b++)
            quantize_block(x + b * 256, &outbuf[st->blk++]);
        st->ns += mono_ns() - t;
    } else {
        for (int b = 0; b < 4; b++) {
            if (arm == CUR) {
                uint64_t t = mono_ns(); st->pairs++;
                quantize_block(x + b * 256, &outbuf[st->blk++]);
                st->ns += mono_ns() - t;
            } else if (arm == SAMPLED16 && (st->sites & 15) == 0) {
                uint64_t t = mono_ns(); st->pairs++;
                quantize_block(x + b * 256, &outbuf[st->blk++]);
                st->ns += (mono_ns() - t) * 16;
            } else {
                quantize_block(x + b * 256, &outbuf[st->blk++]);
            }
            st->sites++;
        }
    }
    st->calls++; st->blocks += 4;
}

// One quantize_input call: nb blocks, shipped = 1 pair per call.
static void qinput_call(St *st, int arm, int nb) {
    const float *x = inbuf[st->buf++ & (NBUF - 1)];
    int timed = (arm == CUR || arm == PERCALL) ||
                (arm == SAMPLED16 && (st->sites & 15) == 0);
    uint64_t t = timed ? mono_ns() : 0;
    if (timed) st->pairs++;
    for (int b = 0; b < nb; b++)
        quantize_block(x + (b % 12) * 256, &outbuf[st->blk++]);
    if (timed) st->ns += (mono_ns() - t) * (arm == SAMPLED16 ? 16 : 1);
    st->sites++;
    st->calls++; st->blocks += nb;
}

static void step(St *st, int arm) {
    st->blk = 0;
    uint64_t t1 = (arm == CLOCK1) ? mono_ns() : 0;
    if (arm == CLOCK1) st->pairs++;
    for (int l = 0; l < LAYERS; l++) {
        rmsnorm_call(st, arm);
        qinput_call(st, arm, 4);   // wo, cols 1024
        rmsnorm_call(st, arm);
        qinput_call(st, arm, 12);  // down, cols 3072
    }
    rmsnorm_call(st, arm);         // final norm
    if (arm == CLOCK1) st->ns += mono_ns() - t1;
}

// ---- pool dispatch clocks: 57 dispatches/step-equivalent ----
static _Atomic uint64_t pool_stats[5];
static volatile int pool_stats_on = 1;
enum { POOLCUR, POOLOFF, POOLOFFAA, NPOOL };
static const char *poolnames[NPOOL] = {"poolcur", "pooloff", "pooloffAA"};

static void pool_step(int arm) {
    for (int i = 0; i < 57; i++) {
        if (arm == POOLCUR) {
            uint64_t t0 = mono_ns();          // t0
            uint64_t dispatch = mono_ns() - t0; // dispatch elapsed
            uint64_t tw = mono_ns();          // t_wait
            uint64_t wait = mono_ns() - tw;   // wait elapsed
            uint64_t wall = mono_ns() - t0;   // wall elapsed
            atomic_fetch_add_explicit(&pool_stats[0], 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&pool_stats[1], 1048576, memory_order_relaxed);
            atomic_fetch_add_explicit(&pool_stats[2], wall, memory_order_relaxed);
            atomic_fetch_add_explicit(&pool_stats[3], dispatch, memory_order_relaxed);
            atomic_fetch_add_explicit(&pool_stats[4], wait, memory_order_relaxed);
        } else {
            if (pool_stats_on) { /* flag branch, clocks off */ }
            atomic_fetch_add_explicit(&pool_stats[0], 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&pool_stats[1], 1048576, memory_order_relaxed);
        }
    }
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(void) {
    uint32_t seed = 12345;
    for (int i = 0; i < NBUF; i++)
        for (int j = 0; j < BUFLEN; j++) {
            seed = seed * 1664525u + 1013904223u;
            inbuf[i][j] = ((seed >> 8) / 16777216.0f - 0.5f) *
                          (0.5f + (i % 7) * 0.3f);
        }

    // Exactness: one step per arm, same input sequence.
    long ref_calls = -1, ref_blocks = -1;
    int exact_fails = 0;
    for (int arm = 0; arm < NARMS; arm++) {
        St st = {0};
        step(&st, arm);
        if (arm == 0) {
            memcpy(refbuf, outbuf, sizeof outbuf);
            ref_calls = st.calls; ref_blocks = st.blocks;
        }
        int ok = memcmp(refbuf, outbuf, sizeof outbuf) == 0 &&
                 st.calls == ref_calls && st.blocks == ref_blocks;
        if (!ok) exact_fails++;
        printf("EXACT %s %s calls=%ld blocks=%ld pairs/step=%ld "
               "stats_ns/step=%llu\n", names[arm], ok ? "PASS" : "FAIL",
               st.calls, st.blocks, st.pairs,
               (unsigned long long)st.ns);
    }
    printf("EXACT_FAILS %d\n", exact_fails);

    // Interleaved cycles: each cycle every arm runs 3 steps,
    // start order rotated; paired deltas per cycle vs clock0.
    enum { CYCLES = 120, PER = 3 };
    static double cyc_us[NARMS][CYCLES];
    static uint64_t tot_stats[NARMS];
    St sts[NARMS];
    for (int a = 0; a < NARMS; a++) { memset(&sts[a],0,sizeof(St)); tot_stats[a]=0; }
    for (int c = 0; c < CYCLES; c++) {
        for (int k = 0; k < NARMS; k++) {
            int arm = (k + c) % NARMS;
            uint64_t t = cpu_ns();
            for (int i = 0; i < PER; i++) step(&sts[arm], arm);
            cyc_us[arm][c] = (cpu_ns() - t) / 1000.0 / PER;
        }
    }
    for (int arm = 0; arm < NARMS; arm++) {
        double m[CYCLES]; memcpy(m, cyc_us[arm], sizeof m);
        printf("ARM %s median_us_per_step=%.3f stats_us_per_step=%.3f\n",
               names[arm], median(m, CYCLES),
               sts[arm].ns / 1000.0 / (CYCLES * PER));
    }
    for (int arm = 0; arm < NARMS; arm++) {
        if (arm == CLOCK0) continue;
        double d[CYCLES], ratio[CYCLES];
        for (int c = 0; c < CYCLES; c++) {
            d[c] = cyc_us[arm][c] - cyc_us[CLOCK0][c];
            ratio[c] = cyc_us[arm][c] / cyc_us[CLOCK0][c];
        }
        double dlo = 1e9, dhi = -1e9;
        for (int c = 0; c < CYCLES; c++) {
            if (d[c] < dlo) dlo = d[c];
            if (d[c] > dhi) dhi = d[c];
        }
        printf("PAIRED %s-clock0 median_us=%.3f range=[%.3f,%.3f] "
               "ratio_median=%.4f\n", names[arm], median(d, CYCLES),
               dlo, dhi, median(ratio, CYCLES));
    }
    printf("SAMPLED_STATS_RATIO total=%.3f\n",
           (double)sts[SAMPLED16].ns / (double)sts[CUR].ns);
    printf("PERCALL_STATS_RATIO total=%.3f\n",
           (double)sts[PERCALL].ns / (double)sts[CUR].ns);

    // Pool arms: many step-equivalents (empty dispatch).
    enum { PSTEPS = 20000 };
    static double pus[NPOOL][ROUNDS];
    for (int r = 0; r < ROUNDS; r++) {
        for (int k = 0; k < NPOOL; k++) {
            int arm = (k + r) % NPOOL;
            uint64_t t = cpu_ns();
            for (int s = 0; s < PSTEPS; s++) pool_step(arm);
            pus[arm][r] = (cpu_ns() - t) / 1000.0 / PSTEPS;
        }
    }
    for (int arm = 0; arm < NPOOL; arm++) {
        double m[ROUNDS]; memcpy(m, pus[arm], sizeof m);
        printf("POOL %s median_us_per_step=%.3f\n",
               poolnames[arm], median(m, ROUNDS));
    }
    for (int arm = 0; arm < NPOOL; arm++) {
        if (arm == POOLOFF) continue;
        double d[ROUNDS], ratio[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) {
            d[r] = pus[arm][r] - pus[POOLOFF][r];
            ratio[r] = pus[arm][r] / pus[POOLOFF][r];
        }
        printf("POOL_PAIRED %s-pooloff median_us=%.3f ratio_median=%.4f\n",
               poolnames[arm], median(d, ROUNDS), median(ratio, ROUNDS));
    }
    printf("POOL_STATS_SINK %llu\n",
           (unsigned long long)atomic_load(&pool_stats[2]));
    return exact_fails ? 1 : 0;
}
