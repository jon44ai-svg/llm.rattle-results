// s199 prototype: measured dispatch autotune (perf-dispatch/DESIGN.md
// policy input 2). At startup, microbench the three dot kernels at
// small size in both regimes and pick per-regime winners:
//   decode  = streaming weights (read once)  -> 34 MiB u, 1 pass
//   prefill = cache-resident weights (reuse) ->  1 MiB u, 3 passes
// Kernels/data contract copied from perf-dispatch/dispatch_bench.c
// (u in 0..15, q in -127..127, 1024 cols); every timed run is
// checksum-verified against the scalar oracle, so a wrong pick can
// cost speed, never correctness (integer dot is exact on all paths).
//
// Policy order (DESIGN.md): (1) RATTLE_DISPATCH override
// (avx2|avx-vnni-256|avx512-vnni-512|static|auto), (2) autotune,
// (3) static default table. Hysteresis: a wider path must beat the
// narrower incumbent by a margin to be picked (decode 10%, prefill
// 5%) -- on this VM 512-bit streaming loses ~2x [VM t1] and its
// cache win is only ~1.12x, so ties/noise resolve narrow, which is
// also the proved/simpler body. Rounds are interleaved round-robin
// (rotating start order) and the min decides, under a hard time
// budget (RATTLE_AUTOTUNE_BUDGET_MS, default 60). Total autotune wall time (alloc+fill+checksum+timing) is
// measured and reported as the startup overhead.

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS 1024
#define ROUNDS 7 // max; per-regime rounds below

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
            __m256i p0 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i)),
                _mm256_loadu_si256((const __m256i *)(q + i)));
            __m256i p1 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 32)),
                _mm256_loadu_si256((const __m256i *)(q + i + 32)));
            __m256i p2 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 64)),
                _mm256_loadu_si256((const __m256i *)(q + i + 64)));
            __m256i p3 = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i *)(row + i + 96)),
                _mm256_loadu_si256((const __m256i *)(q + i + 96)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
        }
        __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1),
                                       _mm256_add_epi32(acc2, acc3));
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc),
                                  _mm256_extracti128_si256(acc, 1));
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
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc),
                                  _mm256_extracti128_si256(acc, 1));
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

enum path { P_SCALAR, P_AVX2, P_VNNI256, P_VNNI512, P_N };

struct variant {
    const char *name;
    dot_rows_fn fn;
    int supported;
};

struct choice {
    enum path decode, prefill;
    const char *source; // "override" | "autotune" | "static"
    double overhead_ms; // autotune wall time, 0 if not run
    double gelem[2][P_N]; // [regime][path], 0 = not measured
    int checksum_ok;
};

// Static default (DESIGN.md): vnni-256 decode, 512 prefill only
// where present (autotune is what confirms it; static is the safe
// no-measurement fallback, so prefill also stays 256-wide unless
// 512 is the *only* VNNI -- never widest-first on faith).
static void static_choice(struct variant *v, struct choice *c) {
    c->decode = c->prefill = P_SCALAR;
    if (v[P_AVX2].supported) c->decode = c->prefill = P_AVX2;
    if (v[P_VNNI256].supported) c->decode = c->prefill = P_VNNI256;
    else if (v[P_VNNI512].supported) c->decode = c->prefill = P_VNNI512;
    c->source = "static";
}

// Fast fill: one RNG row, then exponential memcpy. Values stay in
// contract (u 0..15); identical rows are fine for a dot-rate probe
// and keep fill out of the overhead budget.
static uint8_t *make_u(long rows, uint64_t *seed) {
    uint8_t *u = malloc((size_t)rows * COLS);
    if (!u) return NULL;
    // 64 KiB random pattern tiled by doubling memcpy (rows repeat
    // every 64 rows; fill stays memcpy-bandwidth, not RNG-bound).
    uint8_t pat[65536 + COLS];
    for (size_t i = 0; i < sizeof(pat); i++) {
        *seed = *seed * 6364136223846793005ULL + 1442695040888963407ULL;
        pat[i] = (uint8_t)((*seed >> 33) % 16);
    }
    long total = rows * COLS;
    memcpy(u, pat, total < 65536 ? total : 65536);
    for (long filled = 65536; filled < total;) {
        long cpy = filled < total - filled ? filled : total - filled;
        memcpy(u + filled, u, cpy);
        filled += cpy;
    }
    return u;
}

// Returns 0 on success, -1 on checksum mismatch / OOM (caller then
// falls back to static -- autotune must never break startup).
static int autotune(struct variant *v, struct choice *c) {
    struct regime {
        const char *name;
        long rows, passes, chunk; // chunk<rows: rotating sub-probe
        int rounds;
        double margin; // wider path must beat incumbent by this ratio
    } regimes[2] = {
        {"decode/stream", 34816, 1, 8192, 4, 1.10}, // 34 MiB buf, 8 MiB chunks
        {"prefill/cache", 1024, 3, 1024, 5, 1.05}, // 1 MiB u, reuse
    };
    int8_t q[COLS];
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < COLS; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        q[i] = (int8_t)((seed >> 33) % 255 - 127);
    }
    c->checksum_ok = 1;
    // Hard budget: contention/quota can stretch any fixed-size probe
    // 10x, so stop starting new timed runs past the deadline once
    // every supported path has >=1 sample in the regime. Statistic
    // is min, not median: contention only ever adds time, so the
    // fastest round is the least contaminated (median-of-3 flipped
    // the decode pick to avx2 under quota bursts in testing).
    double budget_ms = 60.0;
    const char *b = getenv("RATTLE_AUTOTUNE_BUDGET_MS");
    if (b) budget_ms = atof(b);
    double deadline = now_s() + budget_ms * 1e-3;
    for (int g = 0; g < 2; g++) {
        long rows = regimes[g].rows, passes = regimes[g].passes;
        uint8_t *u = make_u(rows, &seed);
        if (!u) return -1;
        // Scalar oracle on a subset only (full scalar stream would
        // dominate the overhead budget); chain the full checksum
        // through avx2, itself scalar-verified on the subset. With
        // no avx2, fall back to full scalar (correct, slower).
        long sub = rows < 2048 ? rows : 2048;
        long chunk = regimes[g].chunk;
        int nchunks = (int)(rows / chunk);
        int64_t expect[64];
        if (v[P_AVX2].supported) {
            if (dot_avx2(u, q, sub) != dot_scalar(u, q, sub)) {
                printf("CHECKSUM MISMATCH %s avx2-vs-scalar subset\n",
                       regimes[g].name);
                c->checksum_ok = 0;
                free(u);
                return -1;
            }
            // Buffer tiles every 64 rows (64 KiB pattern) and chunk
            // starts are 64-row aligned, so chunk expect is exact
            // from one 64-row dot -- no full-buffer expect pass.
            int64_t period = dot_avx2(u, q, 64);
            for (int ci = 0; ci < nchunks; ci++)
                expect[ci] = period * (chunk / 64);
        } else {
            int64_t period = dot_scalar(u, q, 64);
            for (int ci = 0; ci < nchunks; ci++)
                expect[ci] = period * (chunk / 64);
        }
        double times[P_N][ROUNDS];
        for (int p = 0; p < P_N; p++)
            for (int r = 0; r < ROUNDS; r++) times[p][r] = -1;
        int samples[P_N] = {0};
        for (int round = 0; round < regimes[g].rounds; round++) {
            // Rotate start order so a steal spike does not always
            // land on the same path.
            for (int k = 0; k < P_N; k++) {
                int p = (k + round) % P_N;
                if (p == P_SCALAR || !v[p].supported) {
                    times[p][round] = -1;
                    continue;
                }
                if (samples[p] > 0 && now_s() > deadline) {
                    times[p][round] = -1;
                    continue;
                }
                samples[p]++;
                // Rotating chunk: consecutive samples touch
                // different 8 MiB slices of the 34 MiB buffer, so
                // stream samples stay DRAM-shaped without paying a
                // full-buffer pass per sample. Chunk reuse comes
                // after ~32 MiB of intervening traffic (~L3 size).
                int ci = (round * P_N + k) % nchunks;
                const uint8_t *cu = u + (long)ci * chunk * COLS;
                double t0 = now_s();
                int64_t sum = 0;
                for (long pass = 0; pass < passes; pass++)
                    sum += v[p].fn(cu, q, chunk);
                times[p][round] = now_s() - t0;
                if (sum != expect[ci] * passes) {
                    printf("CHECKSUM MISMATCH %s %s round %d\n",
                           regimes[g].name, v[p].name, round);
                    c->checksum_ok = 0;
                    free(u);
                    return -1;
                }
            }
            // Early exit: once every path has a sample and the
            // spread is already implausible, more rounds only burn
            // startup time -- the trust gate will pick static.
            int all = 1;
            double lo = 1e30, hi = 0;
            for (int p = P_AVX2; p < P_N; p++) {
                if (!v[p].supported) continue;
                if (samples[p] == 0) { all = 0; break; }
                double best = 1e30;
                for (int r = 0; r <= round; r++)
                    if (times[p][r] > 0 && times[p][r] < best)
                        best = times[p][r];
                double rate = (double)chunk * COLS * passes / best;
                if (rate < lo) lo = rate;
                if (rate > hi) hi = rate;
            }
            if (all && hi > 2.5 * lo) break;
        }
        double elems = (double)chunk * COLS * passes;
        for (int p = P_AVX2; p < P_N; p++) {
            if (!v[p].supported) continue;
            double best = 1e30;
            for (int r = 0; r < regimes[g].rounds; r++)
                if (times[p][r] > 0 && times[p][r] < best) best = times[p][r];
            c->gelem[g][p] = elems / best / 1e9;
        }
        free(u);
        // Trust gate: clean dot-path ratios are <=~1.5x (s133);
        // a >2.5x spread means a quota/throttle burst covered a
        // path's samples, so distrust this regime and use static.
        double lo = 1e30, hi = 0;
        for (int p = P_AVX2; p < P_N; p++) {
            if (!v[p].supported) continue;
            if (c->gelem[g][p] < lo) lo = c->gelem[g][p];
            if (c->gelem[g][p] > hi) hi = c->gelem[g][p];
        }
        if (hi > 2.5 * lo) {
            struct choice st;
            memset(&st, 0, sizeof(st));
            static_choice(v, &st);
            printf("%s: spread %.1fx implausible (contamination), "
                   "static pick %s\n", regimes[g].name, hi / lo,
                   v[g == 0 ? st.decode : st.prefill].name);
            if (g == 0) c->decode = st.decode; else c->prefill = st.prefill;
            continue;
        }
        // Pick narrow-to-wide with hysteresis margin.
        enum path pick = P_SCALAR;
        for (int p = P_AVX2; p < P_N; p++) {
            if (!v[p].supported) continue;
            if (pick == P_SCALAR ||
                c->gelem[g][p] > c->gelem[g][pick] * regimes[g].margin)
                pick = (enum path)p;
        }
        if (g == 0) c->decode = pick; else c->prefill = pick;
    }
    c->source = "autotune";
    return 0;
}

int main(void) {
    __builtin_cpu_init();
    struct variant v[P_N] = {
        {"scalar", dot_scalar, 1},
        {"avx2", dot_avx2, __builtin_cpu_supports("avx2")},
        {"avx-vnni-256", dot_avx_vnni, __builtin_cpu_supports("avxvnni")},
        {"avx512-vnni-512", dot_avx512_vnni,
         __builtin_cpu_supports("avx512vnni") &&
             __builtin_cpu_supports("avx512bw") &&
             __builtin_cpu_supports("avx512vl")},
    };
    for (int p = P_AVX2; p < P_N; p++)
        printf("cpu supports %-16s %s\n", v[p].name,
               v[p].supported ? "yes" : "NO");

    struct choice c;
    memset(&c, 0, sizeof(c));
    const char *ov = getenv("RATTLE_DISPATCH");
    int forced = -1;
    if (ov && strcmp(ov, "auto") != 0 && strcmp(ov, "static") != 0) {
        for (int p = P_SCALAR; p < P_N; p++)
            if (strcmp(ov, v[p].name) == 0) forced = p;
        if (forced < 0)
            printf("RATTLE_DISPATCH=%s unknown, ignoring\n", ov);
        else if (!v[forced].supported) {
            printf("RATTLE_DISPATCH=%s unsupported here, falling back\n", ov);
            forced = -1;
        }
    }
    if (forced >= 0) {
        c.decode = c.prefill = (enum path)forced;
        c.source = "override";
        c.checksum_ok = 1; // no timing runs; kernels verified in autotune/CI
    } else if (ov && strcmp(ov, "static") == 0) {
        static_choice(v, &c);
        c.checksum_ok = 1;
    } else {
        double t0 = now_s();
        if (autotune(v, &c) != 0) {
            printf("autotune failed, static fallback\n");
            static_choice(v, &c);
        }
        c.overhead_ms = (now_s() - t0) * 1e3;
    }

    const char *regime_names[2] = {"decode/stream", "prefill/cache"};
    for (int g = 0; g < 2; g++) {
        printf("%-14s", regime_names[g]);
        for (int p = P_AVX2; p < P_N; p++)
            if (c.gelem[g][p] > 0)
                printf("  %s %.2f Gelem/s", v[p].name, c.gelem[g][p]);
        printf("\n");
    }
    printf("choice decode=%s prefill=%s source=%s overhead=%.2f ms "
           "checksum=%s\n",
           v[c.decode].name, v[c.prefill].name, c.source, c.overhead_ms,
           c.checksum_ok ? "OK" : "FAIL");
    return c.checksum_ok ? 0 : 1;
}
