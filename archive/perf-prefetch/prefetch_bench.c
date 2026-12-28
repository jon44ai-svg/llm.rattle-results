// s130 prefetch distance sweep, Q4_K r64-nib / Q6_K r32-i8 repacked
// decode-stream shapes. Both layouts stream 4096 B per (row-group,
// 256-col block): Q4 u[rg][blk][j8][k16][pair32], Q6
// c[rg][blk][j16][k8][lane32]. Kernel mimics Rattle codegen
// (vpmovzxbw/vpmovsxbw + vpmullw, i16 acc; perf-repack disasm).
// Prefetch distance in 64 B lines ahead of the load pointer,
// issued once per line (every 2nd 32 B chunk). dist 0 = none.
// Paired same-round ratios vs dist 0, rotated order, median.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Widen low/high 16 bytes of v to i16 lanes.
static inline __m256i widen_lo_u8(__m256i v) {
    return _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v));
}
static inline __m256i widen_hi_u8(__m256i v) {
    return _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1));
}
static inline __m256i widen_lo_i8(__m256i v) {
    return _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v));
}
static inline __m256i widen_hi_i8(__m256i v) {
    return _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
}

#define PF(DIST, HINT)                                                     \
    do {                                                                   \
        if (DIST) _mm_prefetch((const char *)(p + (DIST) * 64), HINT);    \
    } while (0)

// One pass over nbytes (multiple of 4096). q16 = activation lanes.
__attribute__((target("avx2"))) static int64_t
run_q4(const uint8_t *base, size_t nbytes, int dist, int nta) {
    const __m256i mask = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_set1_epi16(7);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    const uint8_t *end = base + nbytes;
    for (const uint8_t *p = base; p < end; p += 64) {
        if (nta) PF(dist, _MM_HINT_NTA); else PF(dist, _MM_HINT_T0);
        for (int c = 0; c < 2; c++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + c * 32));
            __m256i lo = _mm256_and_si256(v, mask);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            acc0 = _mm256_add_epi16(acc0, _mm256_mullo_epi16(widen_lo_u8(lo), q));
            acc1 = _mm256_add_epi16(acc1, _mm256_mullo_epi16(widen_hi_u8(lo), q));
            acc0 = _mm256_add_epi16(acc0, _mm256_mullo_epi16(widen_lo_u8(hi), q));
            acc1 = _mm256_add_epi16(acc1, _mm256_mullo_epi16(widen_hi_u8(hi), q));
        }
    }
    __m256i a = _mm256_add_epi16(acc0, acc1);
    int16_t lanes[16];
    _mm256_storeu_si256((__m256i *)lanes, a);
    int64_t s = 0;
    for (int i = 0; i < 16; i++) s += lanes[i];
    return s;
}

__attribute__((target("avx2"))) static int64_t
run_q6(const uint8_t *base, size_t nbytes, int dist, int nta) {
    const __m256i q = _mm256_set1_epi16(7);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    const uint8_t *end = base + nbytes;
    for (const uint8_t *p = base; p < end; p += 64) {
        if (nta) PF(dist, _MM_HINT_NTA); else PF(dist, _MM_HINT_T0);
        for (int c = 0; c < 2; c++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + c * 32));
            acc0 = _mm256_add_epi16(acc0, _mm256_mullo_epi16(widen_lo_i8(v), q));
            acc1 = _mm256_add_epi16(acc1, _mm256_mullo_epi16(widen_hi_i8(v), q));
        }
    }
    __m256i a = _mm256_add_epi16(acc0, acc1);
    int16_t lanes[16];
    _mm256_storeu_si256((__m256i *)lanes, a);
    int64_t s = 0;
    for (int i = 0; i < 16; i++) s += lanes[i];
    return s;
}

typedef int64_t (*run_fn)(const uint8_t *, size_t, int, int);
struct variant { int dist; int nta; const char *name; };
static const struct variant VARIANTS[] = {
    {0, 0, "d0-none"}, {1, 0, "d1"},  {2, 0, "d2"},  {3, 0, "d3"},
    {4, 0, "d4"},      {6, 0, "d6"},  {8, 0, "d8"},  {12, 0, "d12"},
    {16, 0, "d16"},    {4, 1, "d4-nta"}, {8, 1, "d8-nta"},
};
#define NV (sizeof(VARIANTS) / sizeof(VARIANTS[0]))
#define ROUNDS 15

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Segment-interleaved pairing: alternate d0 / variant per segment
// inside one pass, accumulate times. Quota/steal phase flips hit
// both sides near-equally, unlike whole-pass ABBA under loadavg ~9.
static void bench(const char *label, run_fn fn, const uint8_t *buf,
                  size_t nbytes, size_t seg) {
    int64_t checks[NV];
    for (size_t v = 0; v < NV; v++)
        checks[v] = fn(buf, nbytes, VARIANTS[v].dist, VARIANTS[v].nta);
    printf("\n%s  %.0f MiB/pass seg=%.0f KiB rounds=%d\n", label,
           nbytes / 1048576.0, seg / 1024.0, ROUNDS);
    printf("%-8s %10s %10s %10s  checksum\n", "variant", "paired_vs_d0", "best_round",
           "d0_GB/s");
    int all_same = 1;
    size_t nseg = nbytes / seg;
    for (size_t v = 1; v < NV; v++) {
        double ratios[ROUNDS], d0s[ROUNDS], best_ratio = 0, best_sum = 1e30;
        for (int r = 0; r < ROUNDS; r++) {
            double ta = 0, tb = 0;
            // Disjoint segments: d0 on even, variant on odd (swap
            // per round). Same-segment re-touch would be L2-warm.
            for (size_t sg = 0; sg < nseg; sg++) {
                const uint8_t *p = buf + sg * seg;
                int is_a = ((sg + r) & 1) == 0;
                double t0 = now_s();
                volatile int64_t s =
                    is_a ? fn(p, seg, 0, 0)
                         : fn(p, seg, VARIANTS[v].dist, VARIANTS[v].nta);
                (void)s;
                if (is_a) ta += now_s() - t0; else tb += now_s() - t0;
            }
            ratios[r] = ta / tb;
            if (ta + tb < best_sum) { best_sum = ta + tb; best_ratio = ta / tb; }
            d0s[r] = (double)(nbytes / 2) / ta / 1e9;
        }
        qsort(ratios, ROUNDS, sizeof(double), cmp_double);
        qsort(d0s, ROUNDS, sizeof(double), cmp_double);
        printf("%-8s %10.3f %10.3f %10.2f  %lld\n", VARIANTS[v].name,
               ratios[ROUNDS / 2], best_ratio, d0s[ROUNDS / 2],
               (long long)checks[v]);
        if (checks[v] != checks[0]) all_same = 0;
    }
    printf("checksums %s (d0=%lld)\n", all_same ? "ALL MATCH" : "MISMATCH!",
           (long long)checks[0]);
}

int main(void) {
    const size_t stream = 128u << 20; // > L3 32 MiB: decode stream
    const size_t l3 = 16u << 20;      // L3-resident-ish
    uint8_t *buf = aligned_alloc(4096, stream + (64u << 10));
    if (!buf) { perror("alloc"); return 1; }
    uint32_t rng = 130130;
    for (size_t i = 0; i < stream; i++) {
        rng = rng * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(rng >> 24);
    }
    FILE *f = fopen("/proc/loadavg", "r");
    char la[64] = "?";
    if (f) { if (!fgets(la, sizeof(la), f)) la[0] = '?'; fclose(f); }
    printf("loadavg %s", la);
    bench("Q4 r64-nib stream [VM t1]", run_q4, buf, stream, 256u << 10);
    bench("Q6 r32-i8  stream [VM t1]", run_q6, buf, stream, 256u << 10);
    bench("Q4 r64-nib L3 [VM t1]", run_q4, buf, l3, 256u << 10);
    bench("Q6 r32-i8  L3 [VM t1]", run_q6, buf, l3, 256u << 10);
    free(buf);
    return 0;
}
