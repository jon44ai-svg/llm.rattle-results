// s230 gates: CPUID+XCR0 ladder (synthetic machines), pick policy,
// forced-rung exactness vs scalar oracle, init + per-call overhead,
// paired ISA rates. Bench numbers are [VM t1] when run taskset -c 3.
#include "dispatch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int fails;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("FAIL %s:%d ", __FILE__, __LINE__);                         \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            fails++;                                                           \
        }                                                                      \
    } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Synthetic CPUID vectors.
static struct dispatch_cpuid mk(uint32_t ebx7, uint32_t ecx7, uint32_t eax71,
                                uint64_t xcr0) {
    struct dispatch_cpuid c;
    memset(&c, 0, sizeof(c));
    c.max_leaf = 7;
    c.leaf1_ecx = (1u << 27) | (1u << 28); // OSXSAVE + AVX
    c.leaf7_0_ebx = ebx7;
    c.leaf7_0_ecx = ecx7;
    c.leaf7_1_eax = eax71;
    c.xcr0 = xcr0;
    return c;
}
#define B(n) (1u << (n))

static void test_ladder(void) {
    struct dispatch_features f;
    // This VM class: avx2 + avxvnni + avx512vnni, full XCR0.
    f = dispatch_decode_cpuid(mk(B(5) | B(16) | B(30) | B(31), B(11), B(4),
                                 0xe6));
    CHECK(f.avx2 && f.avxvnni && f.avx512vnni, "full ladder");
    CHECK(dispatch_static_pick(f) == DP_VNNI256,
          "static never widest-first");
    // Zen+ (Jon's PC): avx2 only.
    f = dispatch_decode_cpuid(mk(B(5), 0, 0, 0x6));
    CHECK(f.avx2 && !f.avxvnni && !f.avx512vnni, "zen+ avx2 only");
    CHECK(dispatch_static_pick(f) == DP_AVX2, "zen+ static avx2");
    // Alder-Lake class: avxvnni below v4, no 512.
    f = dispatch_decode_cpuid(mk(B(5), 0, B(4), 0x6));
    CHECK(f.avx2 && f.avxvnni && !f.avx512vnni, "avxvnni no 512");
    // Hypervisor masks zmm state: 512 CPUID bits set, XCR0 lacks
    // opmask/zmm -> must not select 512 (SIGILL guard).
    f = dispatch_decode_cpuid(mk(B(5) | B(16) | B(30) | B(31), B(11), B(4),
                                 0x6));
    CHECK(f.avx2 && f.avxvnni && !f.avx512vnni, "xcr0 zmm masked");
    // OS does not save ymm: everything off despite CPUID bits.
    f = dispatch_decode_cpuid(mk(B(5) | B(16) | B(30) | B(31), B(11), B(4),
                                 0x2));
    CHECK(!f.avx2 && !f.avxvnni && !f.avx512vnni, "xcr0 ymm missing");
    CHECK(dispatch_static_pick(f) == DP_SCALAR, "scalar fallback");
    // No OSXSAVE: XCR0 unreadable, all off.
    struct dispatch_cpuid c = mk(B(5), B(11), B(4), 0xe6);
    c.leaf1_ecx = B(28);
    f = dispatch_decode_cpuid(c);
    CHECK(!f.avx2 && !f.avxvnni && !f.avx512vnni, "no osxsave");
    // Old CPU: max_leaf < 7.
    c = mk(B(5), B(11), B(4), 0xe6);
    c.max_leaf = 1;
    f = dispatch_decode_cpuid(c);
    CHECK(!f.avx2 && !f.avxvnni && !f.avx512vnni, "max_leaf<7");
    // 512-VNNI without BW/VL: incomplete, reject.
    f = dispatch_decode_cpuid(mk(B(5) | B(16), B(11), 0, 0xe6));
    CHECK(!f.avx512vnni, "512 needs BW+VL");
    printf("ladder tests done\n");
}

static void test_pick(void) {
    struct dispatch_features full = {1, 1, 1};
    int trusted = -1;
    // s133-like decode rates: 256 wins streaming, 512 loses.
    double dec[DP_N] = {0, 10, 15, 7};
    CHECK(dispatch_pick_from_rates(dec, full, 1.10, DP_VNNI256, &trusted) ==
                  DP_VNNI256 &&
              trusted == 1,
          "decode pick vnni256");
    // Prefill: 512 wins by 12% > 5% margin.
    double pre[DP_N] = {0, 10, 14, 15.7};
    CHECK(dispatch_pick_from_rates(pre, full, 1.05, DP_VNNI256, &trusted) ==
              DP_VNNI512,
          "prefill pick 512 past margin");
    // 512 wins by only 3% < margin: hysteresis keeps 256.
    double tie[DP_N] = {0, 10, 14, 14.4};
    CHECK(dispatch_pick_from_rates(tie, full, 1.05, DP_VNNI256, &trusted) ==
              DP_VNNI256,
          "hysteresis keeps narrow");
    // Contamination spread >2.5x from non-static path: dropped,
    // remaining comparison trusted (see drop test below).
    double bad[DP_N] = {0, 0.1, 15, 7};
    CHECK(dispatch_pick_from_rates(bad, full, 1.10, DP_VNNI256, &trusted) ==
                  DP_VNNI256 &&
              trusted == 1,
          "drop contaminated avx2");
    // Still >2.5x after drop: trust gate -> static.
    double bad2[DP_N] = {0, 0.1, 15, 3};
    CHECK(dispatch_pick_from_rates(bad2, full, 1.10, DP_VNNI256, &trusted) ==
                  DP_VNNI256 &&
              trusted == 0,
          "trust gate static");
    // Static incumbent: avx2 measured slightly above vnni256 but
    // within margin (throttled-vnni shape) keeps vnni256.
    double inv[DP_N] = {0, 19.6, 20.7, 15.4};
    CHECK(dispatch_pick_from_rates(inv, full, 1.10, DP_VNNI256, &trusted) ==
              DP_VNNI256,
          "static incumbent holds");
    double inv2[DP_N] = {0, 28, 26, 18};
    CHECK(dispatch_pick_from_rates(inv2, full, 1.10, DP_VNNI256, &trusted) ==
              DP_VNNI256,
          "challenger within margin loses");
    // Implausibly-slow non-static path dropped, regime still trusted.
    double drop[DP_N] = {0, 0.59, 44.1, 57.9};
    CHECK(dispatch_pick_from_rates(drop, full, 1.05, DP_VNNI256, &trusted) ==
                  DP_VNNI512 &&
              trusted == 1,
          "drop throttled avx2, pick 512");
    // Static pick itself implausibly low: distrust, static.
    double sdrop[DP_N] = {0, 27, 0.12, 18};
    CHECK(dispatch_pick_from_rates(sdrop, full, 1.10, DP_VNNI256, &trusted) ==
                  DP_VNNI256 &&
              trusted == 0,
          "static throttled -> static");
    // No measurements: static.
    double none[DP_N] = {0, 0, 0, 0};
    CHECK(dispatch_pick_from_rates(none, full, 1.10, DP_AVX2, &trusted) ==
                  DP_AVX2 &&
              trusted == 0,
          "no rates static");
    printf("pick tests done\n");
}

static uint64_t rng_state = 0x123456789abcdefULL;
static uint64_t rng(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return rng_state >> 33;
}

static void test_exactness(struct dispatch_features host) {
    // Edge + random data, every supported rung vs scalar oracle.
    long rows = 257;
    uint8_t *u = malloc(rows * DISPATCH_COLS);
    int8_t *q = malloc(DISPATCH_COLS);
    for (long i = 0; i < rows * DISPATCH_COLS; i++) u[i] = rng() % 16;
    for (int i = 0; i < DISPATCH_COLS; i++) q[i] = (int)(rng() % 255) - 127;
    // Saturating corners: u=15, q=+-127 alternating / constant.
    for (long r = 0; r < 4; r++)
        for (int i = 0; i < DISPATCH_COLS; i++)
            u[r * DISPATCH_COLS + i] = 15;
    int64_t expect = dispatch_kernel(DP_SCALAR)(u, q, rows);
    for (int p = DP_AVX2; p < DP_N; p++) {
        if (!dispatch_supported((enum dispatch_path)p, host)) {
            printf("exactness %-16s SKIP (unsupported)\n",
                   dispatch_path_name((enum dispatch_path)p));
            continue;
        }
        int64_t got = dispatch_kernel((enum dispatch_path)p)(u, q, rows);
        CHECK(got == expect, "%s exact: %lld vs %lld",
              dispatch_path_name((enum dispatch_path)p), (long long)got,
              (long long)expect);
        printf("exactness %-16s %s\n",
               dispatch_path_name((enum dispatch_path)p),
               got == expect ? "OK" : "MISMATCH");
    }
    free(u);
    free(q);
}

static double cpu_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

int main(void) {
    test_ladder();
    test_pick();
    struct dispatch_features host =
        dispatch_decode_cpuid(dispatch_read_cpuid());
    printf("host avx2=%d avxvnni=%d avx512vnni=%d\n", host.avx2,
           host.avxvnni, host.avx512vnni);
    test_exactness(host);

    // Init overhead per policy (env set by caller for override runs;
    // here: static, then auto x5 median-ish min).
    struct dispatch_choice c;
    setenv("RATTLE_DISPATCH", "static", 1);
    double t0 = now_s(), c0 = cpu_s();
    dispatch_init(&c);
    printf("init static: decode=%s prefill=%s wall=%.3f ms cpu=%.3f ms\n",
           dispatch_path_name(c.decode), dispatch_path_name(c.prefill),
           (now_s() - t0) * 1e3, (cpu_s() - c0) * 1e3);
    CHECK(c.decode == dispatch_static_pick(host), "static init pick");

    // Override forces both regimes, zero autotune overhead.
    const char *names[DP_N] = {"scalar", "avx2", "avx-vnni-256",
                               "avx512-vnni-512"};
    for (int p = DP_SCALAR; p < DP_N; p++) {
        if (!dispatch_supported((enum dispatch_path)p, host)) continue;
        setenv("RATTLE_DISPATCH", names[p], 1);
        dispatch_init(&c);
        CHECK(c.decode == (enum dispatch_path)p &&
                  c.prefill == (enum dispatch_path)p &&
                  strcmp(c.source, "override") == 0 && c.overhead_ms == 0,
              "override %s", names[p]);
    }
    printf("override tests done\n");

    unsetenv("RATTLE_DISPATCH");
    double best_wall = 1e30, best_cpu = 1e30;
    for (int i = 0; i < 5; i++) {
        t0 = now_s();
        c0 = cpu_s();
        dispatch_init(&c);
        double w = (now_s() - t0) * 1e3, cp = (cpu_s() - c0) * 1e3;
        if (w < best_wall) best_wall = w;
        if (cp < best_cpu) best_cpu = cp;
        printf("init auto %d: decode=%s prefill=%s source=%s "
               "overhead=%.2f ms checksum=%s rates dec[avx2=%.2f "
               "vnni256=%.2f vnni512=%.2f] pre[%.2f %.2f %.2f] Gelem/s\n",
               i, dispatch_path_name(c.decode),
               dispatch_path_name(c.prefill), c.source, c.overhead_ms,
               c.checksum_ok ? "OK" : "FAIL", c.gelem[0][DP_AVX2],
               c.gelem[0][DP_VNNI256], c.gelem[0][DP_VNNI512],
               c.gelem[1][DP_AVX2], c.gelem[1][DP_VNNI256],
               c.gelem[1][DP_VNNI512]);
        CHECK(c.checksum_ok, "autotune checksum");
        CHECK(c.decode_fn && c.prefill_fn, "fn pointers set");
    }
    printf("init auto best-of-5 wall=%.2f ms cpu=%.2f ms\n", best_wall,
           best_cpu);

    // Per-call dispatch overhead: indirect fn-pointer (branch once
    // per tensor, as designed) vs direct call, small rows=8 tensor.
    // Both call the decode kernel; difference is the indirection.
    long rows = 8;
    uint8_t *u = malloc(rows * DISPATCH_COLS);
    int8_t *q = malloc(DISPATCH_COLS);
    for (long i = 0; i < rows * DISPATCH_COLS; i++) u[i] = rng() % 16;
    for (int i = 0; i < DISPATCH_COLS; i++) q[i] = (int)(rng() % 255) - 127;
    dispatch_dot_fn direct = dispatch_kernel(c.decode);
    volatile int64_t sink = 0;
    int iters = 200000;
    double best_direct = 1e30, best_indirect = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        t0 = now_s();
        for (int i = 0; i < iters; i++) sink += direct(u, q, rows);
        double d = (now_s() - t0) / iters * 1e9;
        if (d < best_direct) best_direct = d;
        t0 = now_s();
        for (int i = 0; i < iters; i++) sink += c.decode_fn(u, q, rows);
        double in = (now_s() - t0) / iters * 1e9;
        if (in < best_indirect) best_indirect = in;
    }
    // Pure call overhead at rows=0 (kernel body is a no-op loop).
    double best0_direct = 1e30, best0_indirect = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        t0 = now_s();
        for (int i = 0; i < iters; i++) sink += direct(u, q, 0);
        double d = (now_s() - t0) / iters * 1e9;
        if (d < best0_direct) best0_direct = d;
        t0 = now_s();
        for (int i = 0; i < iters; i++) sink += c.decode_fn(u, q, 0);
        double in = (now_s() - t0) / iters * 1e9;
        if (in < best0_indirect) best0_indirect = in;
    }
    printf("per-call rows=0: direct=%.2f ns indirect=%.2f ns "
           "overhead=%.2f ns/call\n",
           best0_direct, best0_indirect, best0_indirect - best0_direct);
    printf("per-call rows=8: direct=%.1f ns indirect=%.1f ns "
           "overhead=%.1f ns/call (sink=%lld)\n",
           best_direct, best_indirect, best_indirect - best_direct,
           (long long)sink);
    free(u);
    free(q);

    printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS\n", fails);
    return fails ? 1 : 0;
}
