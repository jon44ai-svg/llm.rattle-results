// s230 dispatch library. Kernels/data contract from perf-dispatch
// (s133) via perf-autotune (s199); detection is explicit CPUID+XCR0
// here (s199 used __builtin_cpu_supports, which a Rattle port cannot).
#include "dispatch.h"

#include <cpuid.h>
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS DISPATCH_COLS
#define ROUNDS 7


typedef dispatch_dot_fn dot_rows_fn;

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

const char *dispatch_path_name(enum dispatch_path p) {
    static const char *names[DP_N] = {"scalar", "avx2", "avx-vnni-256",
                                      "avx512-vnni-512"};
    return (p >= DP_SCALAR && p < DP_N) ? names[p] : "?";
}

struct dispatch_features dispatch_decode_cpuid(struct dispatch_cpuid c) {
    struct dispatch_features f = {0, 0, 0};
    int osxsave = (c.leaf1_ecx >> 27) & 1;
    int avx = (c.leaf1_ecx >> 28) & 1;
    // XCR0: bit1 xmm, bit2 ymm, bit5 opmask, bit6 zmm_hi256, bit7 hi16.
    int ymm_state = osxsave && (c.xcr0 & 0x6) == 0x6;
    int zmm_state = osxsave && (c.xcr0 & 0xe6) == 0xe6;
    if (c.max_leaf >= 7 && avx && ymm_state) {
        f.avx2 = (c.leaf7_0_ebx >> 5) & 1;
        f.avxvnni = (c.leaf7_1_eax >> 4) & 1;
        f.avx512vnni = zmm_state && ((c.leaf7_0_ebx >> 16) & 1) &&
                       ((c.leaf7_0_ebx >> 30) & 1) &&
                       ((c.leaf7_0_ebx >> 31) & 1) &&
                       ((c.leaf7_0_ecx >> 11) & 1);
    }
    return f;
}

struct dispatch_cpuid dispatch_read_cpuid(void) {
    struct dispatch_cpuid c;
    memset(&c, 0, sizeof(c));
    unsigned a, b, cc, d;
    c.max_leaf = __get_cpuid_max(0, NULL);
    if (__get_cpuid(1, &a, &b, &cc, &d)) c.leaf1_ecx = cc;
    if (c.max_leaf >= 7) {
        __cpuid_count(7, 0, a, b, cc, d);
        c.leaf7_0_ebx = b;
        c.leaf7_0_ecx = cc;
        __cpuid_count(7, 1, a, b, cc, d);
        c.leaf7_1_eax = a;
    }
    if ((c.leaf1_ecx >> 27) & 1) { // xgetbv, asm: baseline target lacks it
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        c.xcr0 = ((uint64_t)hi << 32) | lo;
    }
    return c;
}

int dispatch_supported(enum dispatch_path p, struct dispatch_features f) {
    switch (p) {
    case DP_SCALAR: return 1;
    case DP_AVX2: return f.avx2;
    case DP_VNNI256: return f.avxvnni;
    case DP_VNNI512: return f.avx512vnni;
    default: return 0;
    }
}

dispatch_dot_fn dispatch_kernel(enum dispatch_path p) {
    // Caller must check dispatch_supported first; kernels assume ISA.
    switch (p) {
    case DP_SCALAR: return dot_scalar;
    case DP_AVX2: return dot_avx2;
    case DP_VNNI256: return dot_avx_vnni;
    case DP_VNNI512: return dot_avx512_vnni;
    default: return NULL;
    }
}

// Static table: vnni-256 both regimes; 512 only if it is the only
// VNNI (autotune is what earns 512 the prefill slot). Never widest.
enum dispatch_path dispatch_static_pick(struct dispatch_features f) {
    if (f.avxvnni) return DP_VNNI256;
    if (f.avx512vnni) return DP_VNNI512;
    if (f.avx2) return DP_AVX2;
    return DP_SCALAR;
}

enum dispatch_path dispatch_pick_from_rates(const double rates[DP_N],
                                            struct dispatch_features f,
                                            double margin,
                                            enum dispatch_path static_pick,
                                            int *trusted) {
    // Clean dot ratios are <=~1.5x (s133); >2.5x spread means a
    // throttle burst covered someone's samples (s199). Refinement
    // (s230, loadavg ~11): if the implausibly-slow path is not the
    // static pick, drop it and re-check -- its low rate cannot win
    // anyway, and discarding the regime threw away a clean
    // vnni256-vs-512 comparison when only avx2 was throttled. If
    // the static pick itself is implausibly low, distrust all.
    int live[DP_N];
    for (int p = 0; p < DP_N; p++)
        live[p] = p >= DP_AVX2 &&
                  dispatch_supported((enum dispatch_path)p, f) && rates[p] > 0;
    for (;;) {
        double lo = 1e30, hi = 0;
        int slowest = -1, nlive = 0;
        for (int p = DP_AVX2; p < DP_N; p++) {
            if (!live[p]) continue;
            nlive++;
            if (rates[p] < lo) { lo = rates[p]; slowest = p; }
            if (rates[p] > hi) hi = rates[p];
        }
        if (nlive == 0) {
            if (trusted) *trusted = 0;
            return static_pick;
        }
        if (hi <= 2.5 * lo) break;
        if (slowest == (int)static_pick || nlive <= 2) {
            if (trusted) *trusted = 0;
            return static_pick;
        }
        live[slowest] = 0;
    }
    if (trusted) *trusted = 1;
    // Incumbent is the static pick (encodes s133 prior): autotune
    // overrides it only on clear evidence. Narrow-to-wide incumbent
    // let a throttled vnni256 lose decode to avx2 by <margin (s230).
    enum dispatch_path pick = static_pick;
    if (!live[pick]) { // static unmeasured/dropped: best live rate
        double best = 0;
        for (int p = DP_AVX2; p < DP_N; p++)
            if (live[p] && rates[p] > best) {
                best = rates[p];
                pick = (enum dispatch_path)p;
            }
        return pick;
    }
    for (int p = DP_AVX2; p < DP_N; p++) {
        if (!live[p] || p == (int)pick) continue;
        if (rates[p] > rates[pick] * margin) pick = (enum dispatch_path)p;
    }
    return pick;
}

// Fast fill: 64 KiB pattern tiled by doubling memcpy (s199).
static uint8_t *make_u(long rows, uint64_t *seed) {
    uint8_t *u = malloc((size_t)rows * COLS);
    if (!u) return NULL;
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

// Autotune (s199, unchanged policy): interleaved rounds, min decides
// (contention only adds time), hard budget, every timed run checksum-
// verified. Returns 0 ok, -1 on checksum/OOM (caller: static).
static int autotune(struct dispatch_features f, struct dispatch_choice *c) {
    struct regime {
        long rows, passes, chunk;
        int rounds;
        double margin;
    } regimes[2] = {
        {34816, 1, 8192, 4, 1.10}, // decode/stream: 34 MiB, 8 MiB chunks
        {1024, 3, 1024, 5, 1.05},  // prefill/cache: 1 MiB, reuse
    };
    int8_t q[COLS];
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < COLS; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        q[i] = (int8_t)((seed >> 33) % 255 - 127);
    }
    c->checksum_ok = 1;
    double budget_ms = 60.0;
    const char *b = getenv("RATTLE_AUTOTUNE_BUDGET_MS");
    if (b) budget_ms = atof(b);
    double deadline = now_s() + budget_ms * 1e-3;
    enum dispatch_path sp = dispatch_static_pick(f);
    for (int g = 0; g < 2; g++) {
        long rows = regimes[g].rows, passes = regimes[g].passes;
        long chunk = regimes[g].chunk;
        int nchunks = (int)(rows / chunk);
        uint8_t *u = make_u(rows, &seed);
        if (!u) return -1;
        long sub = rows < 2048 ? rows : 2048;
        int64_t expect[64];
        if (f.avx2) {
            if (dot_avx2(u, q, sub) != dot_scalar(u, q, sub)) {
                c->checksum_ok = 0;
                free(u);
                return -1;
            }
            int64_t period = dot_avx2(u, q, 64); // 64-row tile period
            for (int ci = 0; ci < nchunks; ci++)
                expect[ci] = period * (chunk / 64);
        } else {
            int64_t period = dot_scalar(u, q, 64);
            for (int ci = 0; ci < nchunks; ci++)
                expect[ci] = period * (chunk / 64);
        }
        double times[DP_N][ROUNDS];
        int samples[DP_N] = {0};
        for (int p = 0; p < DP_N; p++)
            for (int r = 0; r < ROUNDS; r++) times[p][r] = -1;
        for (int round = 0; round < regimes[g].rounds; round++) {
            for (int k = 0; k < DP_N; k++) {
                int p = (k + round) % DP_N; // rotate start order
                if (p == DP_SCALAR ||
                    !dispatch_supported((enum dispatch_path)p, f))
                    continue;
                // Deadline applies only after 2 samples/path: with 1,
                // a single throttled sample is the min by default and
                // can flip the pick when spread stays under the trust
                // gate (observed s230: decode=avx2 1/5 at loadavg ~11).
                if (samples[p] >= 2 && now_s() > deadline) continue;
                samples[p]++;
                int ci = (round * DP_N + k) % nchunks;
                const uint8_t *cu = u + (long)ci * chunk * COLS;
                double t0 = now_s();
                int64_t sum = 0;
                for (long pass = 0; pass < passes; pass++)
                    sum += dispatch_kernel((enum dispatch_path)p)(cu, q,
                                                                   chunk);
                times[p][round] = now_s() - t0;
                if (sum != expect[ci] * passes) {
                    c->checksum_ok = 0;
                    free(u);
                    return -1;
                }
            }
            // Early exit once spread is already implausible.
            int all = 1;
            double lo = 1e30, hi = 0;
            for (int p = DP_AVX2; p < DP_N; p++) {
                if (!dispatch_supported((enum dispatch_path)p, f)) continue;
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
        for (int p = DP_AVX2; p < DP_N; p++) {
            if (!dispatch_supported((enum dispatch_path)p, f)) continue;
            double best = 1e30;
            for (int r = 0; r < regimes[g].rounds; r++)
                if (times[p][r] > 0 && times[p][r] < best) best = times[p][r];
            if (best < 1e29) c->gelem[g][p] = elems / best / 1e9;
        }
        free(u);
        int trusted = 1;
        enum dispatch_path pick = dispatch_pick_from_rates(
            c->gelem[g], f, regimes[g].margin, sp, &trusted);
        if (g == 0) c->decode = pick; else c->prefill = pick;
    }
    c->source = "autotune";
    return 0;
}

void dispatch_init(struct dispatch_choice *c) {
    memset(c, 0, sizeof(*c));
    struct dispatch_features f =
        dispatch_decode_cpuid(dispatch_read_cpuid());
    enum dispatch_path sp = dispatch_static_pick(f);
    c->decode = c->prefill = sp;
    c->source = "static";
    c->checksum_ok = 1;
    const char *ov = getenv("RATTLE_DISPATCH");
    if (ov && strcmp(ov, "auto") != 0 && strcmp(ov, "static") != 0) {
        int forced = -1;
        for (int p = DP_SCALAR; p < DP_N; p++)
            if (strcmp(ov, dispatch_path_name((enum dispatch_path)p)) == 0)
                forced = p;
        if (forced < 0) {
            fprintf(stderr, "RATTLE_DISPATCH=%s unknown, using auto\n", ov);
        } else if (!dispatch_supported((enum dispatch_path)forced, f)) {
            fprintf(stderr,
                    "RATTLE_DISPATCH=%s unsupported here, static fallback\n",
                    ov);
            goto done;
        } else {
            c->decode = c->prefill = (enum dispatch_path)forced;
            c->source = "override";
            goto done;
        }
    }
    if (ov && strcmp(ov, "static") == 0) goto done;
    {
        double t0 = now_s();
        if (autotune(f, c) != 0) { // checksum/OOM: never break startup
            c->decode = c->prefill = sp;
            c->source = "static";
        }
        c->overhead_ms = (now_s() - t0) * 1e3;
    }
done:
    c->decode_fn = dispatch_kernel(c->decode);
    c->prefill_fn = dispatch_kernel(c->prefill);
}
