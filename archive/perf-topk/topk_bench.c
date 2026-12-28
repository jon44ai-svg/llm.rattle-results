// s154: exact top-k selection over Qwen3 vocab logits.
// Order contract = engine-v17 sample_token temp path: generatable
// candidates sorted by descending logit, ties by ascending id
// (stable merge sort over ids scanned ascending), then truncated.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 151936, SETS = 8, ROUNDS = 15, MAXK = 40 };
typedef struct { float v; int id; } Cand;

static uint64_t rng_state = 0x1541541541541541ULL;
static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545f4914f6cdd1dULL;
}
static double uniform(void) {  // [0,1)
    return (double)(rng_next() >> 40) / 16777216.0;
}

static int cmp_desc(const void *pa, const void *pb) {
    const Cand *a = pa, *b = pb;
    if (a->v != b->v) return a->v > b->v ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}
// Heap order: root is the worst kept candidate (lowest v; on ties
// the highest id, since lower ids win ties).
static int worse(Cand a, Cand b) {
    return a.v < b.v || (a.v == b.v && a.id > b.id);
}
static int better(Cand a, Cand root) {
    return a.v > root.v || (a.v == root.v && a.id < root.id);
}

static void full_sort(const float *logits, const uint8_t *mask, int k,
                      Cand *scratch, Cand *out) {
    int m = 0;
    for (int i = 0; i < N; i++)
        if (mask[i]) scratch[m++] = (Cand){logits[i], i};
    qsort(scratch, (size_t)m, sizeof(Cand), cmp_desc);
    memcpy(out, scratch, (size_t)k * sizeof(Cand));
}

static void sift_down(Cand *h, int k, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, w = i;
        if (l < k && worse(h[l], h[w])) w = l;
        if (r < k && worse(h[r], h[w])) w = r;
        if (w == i) return;
        Cand t = h[i]; h[i] = h[w]; h[w] = t;
        i = w;
    }
}
static void partial_heap(const float *logits, const uint8_t *mask, int k,
                         Cand *scratch, Cand *out) {
    (void)scratch;
    int m = 0, i = 0;
    while (m < k) {
        if (mask[i]) out[m++] = (Cand){logits[i], i};
        i++;
    }
    for (int j = k / 2 - 1; j >= 0; j--) sift_down(out, k, j);
    for (; i < N; i++) {
        if (!mask[i]) continue;
        Cand c = {logits[i], i};
        if (better(c, out[0])) {
            out[0] = c;
            sift_down(out, k, 0);
        }
    }
    qsort(out, (size_t)k, sizeof(Cand), cmp_desc);
}

// One fused scan; keep a small descending array. The common case is
// one compare against the current k-th value. Strict > on insert
// and on shifting keeps earlier ids ahead of equal later ids.
static void threshold_select(const float *logits, const uint8_t *mask,
                             int k, Cand *scratch, Cand *out) {
    (void)scratch;
    int m = 0, i = 0;
    while (m < k) {
        if (mask[i]) out[m++] = (Cand){logits[i], i};
        i++;
    }
    qsort(out, (size_t)k, sizeof(Cand), cmp_desc);
    float thresh = out[k - 1].v;
    for (; i < N; i++) {
        if (!mask[i]) continue;
        float v = logits[i];
        if (!(v > thresh)) continue;
        int pos = k - 1;
        while (pos > 0 && v > out[pos - 1].v) {
            out[pos] = out[pos - 1];
            pos--;
        }
        out[pos] = (Cand){v, i};
        thresh = out[k - 1].v;
    }
}

typedef void (*Variant)(const float *, const uint8_t *, int, Cand *, Cand *);
static const struct { const char *name; Variant fn; int iters; } VARIANTS[] = {
    {"full-sort", full_sort, 2},
    {"partial-heap", partial_heap, 30},
    {"threshold-select", threshold_select, 30},
};
enum { NV = 3 };

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *x, int n) {
    qsort(x, (size_t)n, sizeof(double), cmp_double);
    return x[n / 2];
}

static uint8_t mask_[N];
static float *sets[3][SETS];  // normal-ish, tie-quantized, ascending
static const char *DIST[] = {"normal", "ties", "ascending"};

static void build_inputs(void) {
    for (int i = 0; i < N; i++) {
        // Mostly generatable like Qwen3; mask a special-token tail
        // (keeping stop/think-like exceptions) plus scattered ids.
        mask_[i] = !(i % 9973 == 0 || i >= 151643);
    }
    mask_[151643] = mask_[151645] = mask_[151667] = mask_[151668] = 1;
    for (int d = 0; d < 3; d++)
        for (int s = 0; s < SETS; s++) {
            sets[d][s] = malloc(N * sizeof(float));
            if (!sets[d][s]) { perror("malloc"); exit(1); }
            for (int i = 0; i < N; i++) {
                double v;
                if (d == 0) {  // approx-normal logits + a few peaks
                    v = (uniform() + uniform() + uniform() + uniform() - 2.0) * 4.0;
                    if (i % 30011 == s) v += 12.0;
                } else if (d == 1) {  // coarse levels: heavy exact ties
                    v = (double)((int)(uniform() * 17.0) - 8) * 0.5;
                    if (i % 30011 == s) v = 9.0;
                } else {  // adversarial: nearly every id inserts
                    v = (double)i / N * 20.0 - 10.0 + s * 0.001;
                }
                sets[d][s][i] = (float)v;
            }
            // Masked ids get huge logits: exclusion must be exact.
            for (int i = 0; i < N; i++)
                if (!mask_[i]) sets[d][s][i] = 1e30f;
        }
}

static Cand scratch[N];
static int check_exact(void) {
    Cand ref[MAXK], got[MAXK];
    int bad = 0;
    for (int d = 0; d < 3; d++)
        for (int s = 0; s < SETS; s++)
            for (int ki = 0; ki < 2; ki++) {
                int k = ki ? 40 : 20;
                full_sort(sets[d][s], mask_, k, scratch, ref);
                for (int v = 1; v < NV; v++) {
                    memset(got, 0x5a, sizeof(got));
                    VARIANTS[v].fn(sets[d][s], mask_, k, scratch, got);
                    for (int j = 0; j < k; j++)
                        if (got[j].id != ref[j].id ||
                            memcmp(&got[j].v, &ref[j].v, sizeof(float))) {
                            printf("MISMATCH dist=%s set=%d k=%d var=%s rank=%d "
                                   "got=(%d,%.9g) ref=(%d,%.9g)\n",
                                   DIST[d], s, k, VARIANTS[v].name, j,
                                   got[j].id, got[j].v, ref[j].id, ref[j].v);
                            bad++;
                        }
                }
            }
    printf("exact_check dists=3 sets=%d ks=20,40 variants=heap,threshold "
           "vs full-sort bad=%d\n", SETS, bad);
    return bad;
}

int main(void) {
    build_inputs();
    int generatable = 0;
    for (int i = 0; i < N; i++) generatable += mask_[i];
    printf("vocab=%d generatable=%d sets=%d rounds=%d label=[VM t1]\n",
           N, generatable, SETS, ROUNDS);
    if (check_exact()) return 1;

    volatile long sink = 0;
    for (int d = 0; d < 3; d++)
        for (int ki = 0; ki < 2; ki++) {
            int k = ki ? 40 : 20;
            double per[NV][ROUNDS];
            for (int r = 0; r < ROUNDS; r++) {
                // Paired + rotated order within each round.
                for (int o = 0; o < NV; o++) {
                    int v = (o + r) % NV;
                    Cand out[MAXK];
                    double t0 = now_s();
                    for (int it = 0; it < VARIANTS[v].iters; it++) {
                        VARIANTS[v].fn(sets[d][(r + it) % SETS], mask_, k,
                                       scratch, out);
                        sink += out[0].id + out[k - 1].id;
                    }
                    per[v][r] = (now_s() - t0) / VARIANTS[v].iters * 1e3;
                }
            }
            double med[NV], lo[NV], hi[NV];
            double ratio_heap[ROUNDS], ratio_thr[ROUNDS];
            for (int r = 0; r < ROUNDS; r++) {
                ratio_heap[r] = per[0][r] / per[1][r];
                ratio_thr[r] = per[0][r] / per[2][r];
            }
            for (int v = 0; v < NV; v++) {
                double tmp[ROUNDS];
                memcpy(tmp, per[v], sizeof(tmp));
                med[v] = median(tmp, ROUNDS);
                lo[v] = tmp[0]; hi[v] = tmp[ROUNDS - 1];
                printf("dist=%s k=%d var=%s ms_median=%.4f ms_min=%.4f "
                       "ms_max=%.4f [VM t1]\n",
                       DIST[d], k, VARIANTS[v].name, med[v], lo[v], hi[v]);
            }
            printf("dist=%s k=%d paired_speedup_vs_full heap_median=%.1fx "
                   "threshold_median=%.1fx [VM t1]\n",
                   DIST[d], k, median(ratio_heap, ROUNDS),
                   median(ratio_thr, ROUNDS));
        }
    printf("sink=%ld\nALL EXACT\n", (long)sink);
    return 0;
}
