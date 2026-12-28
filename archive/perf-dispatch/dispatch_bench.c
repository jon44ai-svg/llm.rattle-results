// s133 microbench: integer dot inner loops for Q4_K/Q6_K matvec.
// Three paths over identical data, checksum-verified identical:
//   avx2        vpmaddubsw + vpmaddwd (256-bit)  [proved-crate shape]
//   avx-vnni    vpdpbusd (256-bit, EVEX/VEX encoding via AVX-VNNI)
//   avx512-vnni vpdpbusd (512-bit)
// Shape mirrors decode matvec: R weight rows x C cols, one shared
// activation row q[C] reused for every row. u in 0..15 (unpacked Q4
// values, as in crates/q4k-asm), q in -127..127 (Q8_K activations).
// Nibble unpack / scales / epilogue are excluded on purpose: this
// isolates the dot instruction choice, which is what dispatch picks.
//
// Overflow: per row C=1024, worst |dot| = 1024*15*127 = 1.95e6, and
// i32 accumulator lanes stay far inside range; row dots sum into i64.
//
// Baseline binary is generic x86-64; each kernel carries its own
// target attribute and main() dispatches via __builtin_cpu_supports,
// the same ladder DESIGN.md proposes for the engine.

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS 1024

typedef int64_t (*dot_rows_fn)(const uint8_t *u, const int8_t *q, long rows);

static int64_t dot_scalar(const uint8_t *u, const int8_t *q, long rows) {
    int64_t total = 0;
    for (long r = 0; r < rows; r++) {
        const uint8_t *row = u + r * COLS;
        int32_t dot = 0;
        for (int i = 0; i < COLS; i++) dot += row[i] * q[i];
        total += dot;
    }
    return total;
}

__attribute__((target("avx2")))
static int64_t dot_avx2(const uint8_t *u, const int8_t *q, long rows) {
    const __m256i ones = _mm256_set1_epi16(1);
    int64_t total = 0;
    for (long r = 0; r < rows; r++) {
        const uint8_t *row = u + r * COLS;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
        for (int i = 0; i < COLS; i += 128) {
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(q + i));
            __m256i q1 = _mm256_loadu_si256((const __m256i *)(q + i + 32));
            __m256i q2 = _mm256_loadu_si256((const __m256i *)(q + i + 64));
            __m256i q3 = _mm256_loadu_si256((const __m256i *)(q + i + 96));
            __m256i p0 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i)), q0);
            __m256i p1 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 32)), q1);
            __m256i p2 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 64)), q2);
            __m256i p3 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 96)), q3);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
        }
        __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1),
                                       _mm256_add_epi32(acc2, acc3));
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        total += _mm_cvtsi128_si32(s);
    }
    return total;
}

__attribute__((target("avx2,avxvnni")))
static int64_t dot_avx_vnni(const uint8_t *u, const int8_t *q, long rows) {
    int64_t total = 0;
    for (long r = 0; r < rows; r++) {
        const uint8_t *row = u + r * COLS;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
        for (int i = 0; i < COLS; i += 128) {
            acc0 = _mm256_dpbusd_epi32(
                acc0, _mm256_loadu_si256((const __m256i *)(row + i)),
                _mm256_loadu_si256((const __m256i *)(q + i)));
            acc1 = _mm256_dpbusd_epi32(
                acc1, _mm256_loadu_si256((const __m256i *)(row + i + 32)),
                _mm256_loadu_si256((const __m256i *)(q + i + 32)));
            acc2 = _mm256_dpbusd_epi32(
                acc2, _mm256_loadu_si256((const __m256i *)(row + i + 64)),
                _mm256_loadu_si256((const __m256i *)(q + i + 64)));
            acc3 = _mm256_dpbusd_epi32(
                acc3, _mm256_loadu_si256((const __m256i *)(row + i + 96)),
                _mm256_loadu_si256((const __m256i *)(q + i + 96)));
        }
        __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1),
                                       _mm256_add_epi32(acc2, acc3));
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        total += _mm_cvtsi128_si32(s);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int64_t dot_avx512_vnni(const uint8_t *u, const int8_t *q, long rows) {
    int64_t total = 0;
    for (long r = 0; r < rows; r++) {
        const uint8_t *row = u + r * COLS;
        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
        for (int i = 0; i < COLS; i += 256) {
            acc0 = _mm512_dpbusd_epi32(
                acc0, _mm512_loadu_si512(row + i), _mm512_loadu_si512(q + i));
            acc1 = _mm512_dpbusd_epi32(
                acc1, _mm512_loadu_si512(row + i + 64),
                _mm512_loadu_si512(q + i + 64));
            acc2 = _mm512_dpbusd_epi32(
                acc2, _mm512_loadu_si512(row + i + 128),
                _mm512_loadu_si512(q + i + 128));
            acc3 = _mm512_dpbusd_epi32(
                acc3, _mm512_loadu_si512(row + i + 192),
                _mm512_loadu_si512(q + i + 192));
        }
        __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1),
                                       _mm512_add_epi32(acc2, acc3));
        total += _mm512_reduce_add_epi32(acc);
    }
    return total;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

struct variant {
    const char *name;
    dot_rows_fn fn;
    int supported;
};

int main(void) {
    __builtin_cpu_init();
    struct variant variants[] = {
        {"avx2-maddubs", dot_avx2, __builtin_cpu_supports("avx2")},
        {"avx-vnni-256", dot_avx_vnni, __builtin_cpu_supports("avxvnni")},
        {"avx512-vnni-512", dot_avx512_vnni,
         __builtin_cpu_supports("avx512vnni") &&
             __builtin_cpu_supports("avx512bw")},
    };
    const int nvar = sizeof(variants) / sizeof(variants[0]);
    for (int v = 0; v < nvar; v++)
        printf("cpu supports %-16s %s\n", variants[v].name,
               variants[v].supported ? "yes" : "NO (skipped)");

    // Two regimes: cache-resident weights (prefill-like reuse /
    // compute bound) and streaming weights (decode-like, read once).
    struct regime {
        const char *name;
        long rows;
        long passes; // per timed round
    } regimes[] = {
        {"cache  (2048 rows x 1024, 2 MiB u)", 2048, 200},
        {"stream (131072 rows x 1024, 128 MiB u)", 131072, 2},
    };
    const int rounds = 15;

    int8_t *q = malloc(COLS);
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < COLS; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        q[i] = (int8_t)((seed >> 33) % 255 - 127);
    }

    for (size_t g = 0; g < sizeof(regimes) / sizeof(regimes[0]); g++) {
        long rows = regimes[g].rows;
        uint8_t *u = malloc((size_t)rows * COLS);
        if (!u) { fprintf(stderr, "oom\n"); return 1; }
        for (long i = 0; i < rows * COLS; i++) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            u[i] = (uint8_t)((seed >> 33) % 16); // unpacked Q4 values
        }
        int64_t expect = dot_scalar(u, q, rows);
        printf("\n%s  scalar checksum %lld\n", regimes[g].name,
               (long long)expect);

        // Interleave variants round-robin so contention/steal hits
        // all paths in the same window; report medians.
        double times[3][15];
        for (int round = 0; round < rounds; round++) {
            for (int v = 0; v < nvar; v++) {
                if (!variants[v].supported) { times[v][round] = -1; continue; }
                double t0 = now_s();
                int64_t sum = 0;
                for (long p = 0; p < regimes[g].passes; p++)
                    sum += variants[v].fn(u, q, rows);
                times[v][round] = now_s() - t0;
                if (sum != expect * regimes[g].passes) {
                    printf("CHECKSUM MISMATCH %s round %d: %lld != %lld\n",
                           variants[v].name, round, (long long)sum,
                           (long long)(expect * regimes[g].passes));
                    return 1;
                }
            }
        }
        double elems = (double)rows * COLS * regimes[g].passes;
        for (int v = 0; v < nvar; v++) {
            if (!variants[v].supported) continue;
            qsort(times[v], rounds, sizeof(double), cmp_double);
            double med = times[v][rounds / 2];
            double gelem = elems / med / 1e9;
            // Packed Q4_K is 144 B / 256 elem = 0.5625 B/elem; this
            // bench reads unpacked u (1 B/elem) + cached q, so the
            // packed GB/s is the engine-equivalent weight rate.
            printf("%-16s median %8.3f ms  %7.2f Gelem/s  %6.2f GB/s "
                   "packed-equiv (0.5625 B/elem)  min %8.3f ms\n",
                   variants[v].name, med * 1e3, gelem, gelem * 0.5625,
                   times[v][0] * 1e3);
        }
        free(u);
    }
    printf("\nALL CHECKSUMS MATCH scalar oracle\n");
    return 0;
}
