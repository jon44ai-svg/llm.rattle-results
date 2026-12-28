/* s134 oracle check: NEON kernel (emulated on x86) vs scalar oracle.
 * Exact integer equality required; edge cases pin the bounds. */
#include <stdio.h>
#include <stdlib.h>
#include "neon_kernel.h"

static uint32_t rng_state = 0x9E3779B9u;
static uint32_t rnd(void) { /* xorshift32, deterministic */
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void oracle_q4(const uint8_t *u, const uint8_t *scales,
                      const uint8_t *mins, const int8_t *q,
                      int32_t *out_s, int32_t *out_m) {
    int32_t s = 0, m = 0;
    for (int j = 0; j < 8; j++) {
        int32_t d = 0, b = 0;
        for (int k = 0; k < 32; k++) {
            d += (int32_t)u[j * 32 + k] * q[j * 32 + k];
            b += q[j * 32 + k];
        }
        s += (int32_t)scales[j] * d;
        m += (int32_t)mins[j] * b;
    }
    *out_s = s; *out_m = m;
}

static int32_t oracle_q6(const int8_t *c, const int8_t *scales,
                         const int8_t *q) {
    int32_t t = 0;
    for (int j = 0; j < 16; j++) {
        int32_t d = 0;
        for (int k = 0; k < 16; k++)
            d += (int32_t)c[j * 16 + k] * q[j * 16 + k];
        t += (int32_t)scales[j] * d;
    }
    return t;
}

static int check_case(const uint8_t *u, const uint8_t *scales,
                      const uint8_t *mins, const int8_t *c,
                      const int8_t *q6scales, const int8_t *q) {
    uint8_t qs[128];
    int16_t bsums[16];
    for (int j = 0; j < 8; j++)
        for (int k = 0; k < 16; k++)
            qs[j * 16 + k] = (uint8_t)(u[j * 32 + k] |
                                       (u[j * 32 + 16 + k] << 4));
    for (int j = 0; j < 16; j++) {
        int32_t b = 0;
        for (int k = 0; k < 16; k++) b += q[j * 16 + k];
        bsums[j] = (int16_t)b;
    }
    int32_t s, m, os, om;
    q4k_block_dot_neon(qs, scales, mins, q, bsums, &s, &m);
    oracle_q4(u, scales, mins, q, &os, &om);
    int32_t t = q6k_block_dot_neon(c, q6scales, q);
    int32_t ot = oracle_q6(c, q6scales, q);
    if (s != os || m != om || t != ot) {
        printf("FAIL S=%d/%d M=%d/%d T=%d/%d\n", s, os, m, om, t, ot);
        return 1;
    }
    return 0;
}

int main(void) {
    uint8_t u[256], scales[8], mins[8];
    int8_t c[256], q6scales[16], q[256];
    int fails = 0, cases = 0;

    /* Edge cases: extremes that pin overflow/correction bounds. */
    const struct { int u, q, sc, mn, c, q6sc; } edges[] = {
        {15, 127, 63, 63, 31, 127},   /* max positive */
        {15, -127, 63, 63, -32, -128},/* max negative / scale extremes */
        {0, 127, 63, 63, -32, 127},
        {0, -127, 0, 0, 31, -128},
        {8, 127, 63, 1, 0, 127},      /* u'=0: pure correction term */
        {7, -127, 1, 63, -1, -1},
    };
    for (unsigned e = 0; e < sizeof edges / sizeof edges[0]; e++) {
        for (int i = 0; i < 256; i++) {
            u[i] = (uint8_t)edges[e].u;
            c[i] = (int8_t)edges[e].c;
            q[i] = (int8_t)edges[e].q;
        }
        for (int j = 0; j < 8; j++) {
            scales[j] = (uint8_t)edges[e].sc;
            mins[j] = (uint8_t)edges[e].mn;
        }
        for (int j = 0; j < 16; j++) q6scales[j] = (int8_t)edges[e].q6sc;
        fails += check_case(u, scales, mins, c, q6scales, q);
        cases++;
    }
    /* Random cases over the full legal ranges. */
    for (int n = 0; n < 2000; n++) {
        for (int i = 0; i < 256; i++) {
            u[i] = (uint8_t)(rnd() & 15);
            c[i] = (int8_t)((int)(rnd() & 63) - 32);
            q[i] = (int8_t)((int)(rnd() % 255) - 127);
        }
        for (int j = 0; j < 8; j++) {
            scales[j] = (uint8_t)(rnd() & 63);
            mins[j] = (uint8_t)(rnd() & 63);
        }
        for (int j = 0; j < 16; j++)
            q6scales[j] = (int8_t)((int)(rnd() & 255) - 128);
        fails += check_case(u, scales, mins, c, q6scales, q);
        cases++;
    }
    printf("%s: %d cases, %d fails (exact S/M/T vs scalar oracle)\n",
           fails ? "FAIL" : "PASS", cases, fails);
    return fails ? 1 : 0;
}
