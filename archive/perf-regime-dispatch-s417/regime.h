/* Portable regime-split dispatch (s417). Plain C11, no intrinsics,
 * no ISA assumptions: dispatch is on shape/regime only.
 * Contract: u rows x cols values 0..15, q T x cols int8,
 * out T x rows int32. Bounded integer sums => every path exact. */
#ifndef REGIME_H
#define REGIME_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum regime_kernel { RK_NONE = 0, RK_ORACLE, RK_DECODE, RK_REPEAT, RK_BLOCKED, RK_BLOCKED_T };

static const char *regime_name(enum regime_kernel k) {
    switch (k) {
    case RK_NONE: return "none";
    case RK_ORACLE: return "oracle";
    case RK_DECODE: return "decode";
    case RK_REPEAT: return "repeat";
    case RK_BLOCKED: return "blocked";
    case RK_BLOCKED_T: return "blocked_t";
    }
    return "?";
}

/* Pure selector, retuned to s417 measurements [VM t1]: portable
 * (generic SSE2) kernels are compute-bound (~8.8 Gelem/s repeat
 * ceiling vs 6.8 blocked_t), so weight reuse never pays at
 * 3 MiB or 32 MiB, T=4..128 (blocked_t/repeat min 0.13..1.09).
 * Regime split only pays with ISA dot kernels (s133), which are
 * out of scope here (NO VNNI). Blocked paths stay override-only
 * for exactness CI and as the seam where an ISA body would plug
 * in. rows/cols kept in signature for that future selector. */
static enum regime_kernel regime_select(size_t T, size_t rows, size_t cols) {
    (void)rows; (void)cols;
    if (T == 0 || rows == 0 || cols == 0) return RK_NONE;
    return T == 1 ? RK_DECODE : RK_REPEAT;
}

static enum regime_kernel regime_override(void) {
    static int cached = -1; /* getenv once, not per tensor (H9) */
    if (cached >= 0) return (enum regime_kernel)cached;
    const char *e = getenv("RATTLE_REGIME");
    enum regime_kernel k = RK_NONE; /* RK_NONE = auto here */
    if (e && !strcmp(e, "oracle")) k = RK_ORACLE;
    else if (e && !strcmp(e, "decode")) k = RK_DECODE;
    else if (e && !strcmp(e, "repeat")) k = RK_REPEAT;
    else if (e && !strcmp(e, "blocked")) k = RK_BLOCKED;
    cached = (int)k;
    return k;
}

static void kern_oracle(const uint8_t *u, const int8_t *q, int32_t *out,
                        size_t T, size_t rows, size_t cols) {
    for (size_t t = 0; t < T; t++)
        for (size_t r = 0; r < rows; r++) {
            int32_t acc = 0;
            const uint8_t *ur = u + r * cols;
            const int8_t *qt = q + t * cols;
            for (size_t c = 0; c < cols; c++) acc += (int32_t)ur[c] * qt[c];
            out[t * rows + r] = acc;
        }
}

/* One token, 4 partial accumulators over column quarters. */
static void decode_one(const uint8_t *u, const int8_t *q, int32_t *out,
                       size_t rows, size_t cols) {
    size_t qtr = cols / 4;
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *ur = u + r * cols;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t c = 0;
        for (; c < qtr; c++) {
            a0 += (int32_t)ur[c] * q[c];
            a1 += (int32_t)ur[c + qtr] * q[c + qtr];
            a2 += (int32_t)ur[c + 2 * qtr] * q[c + 2 * qtr];
            a3 += (int32_t)ur[c + 3 * qtr] * q[c + 3 * qtr];
        }
        int32_t acc = (a0 + a1) + (a2 + a3);
        for (c = 4 * qtr; c < cols; c++) acc += (int32_t)ur[c] * q[c];
        out[r] = acc;
    }
}

static void kern_repeat(const uint8_t *u, const int8_t *q, int32_t *out,
                        size_t T, size_t rows, size_t cols) {
    for (size_t t = 0; t < T; t++)
        decode_one(u, q + t * cols, out + t * rows, rows, cols);
}

/* Prefill: weight element loaded once, shared across T tokens.
 * Accumulators heap-sized by T (engine T<=128; any T works). */
static void kern_blocked(const uint8_t *u, const int8_t *q, int32_t *out,
                         size_t T, size_t rows, size_t cols) {
    int32_t *acc = malloc(T * sizeof *acc);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *ur = u + r * cols;
        for (size_t t = 0; t < T; t++) acc[t] = 0;
        for (size_t c = 0; c < cols; c++) {
            int32_t w = ur[c];
            for (size_t t = 0; t < T; t++) acc[t] += w * q[t * cols + c];
        }
        for (size_t t = 0; t < T; t++) out[t * rows + r] = acc[t];
    }
    free(acc);
}

/* Prefill with transposed acts qt[c*T+t] (engine ActsT layout):
 * inner loop over t is contiguous in both qt and acc. */
static void kern_blocked_t(const uint8_t *u, const int8_t *qt, int32_t *out,
                           size_t T, size_t rows, size_t cols) {
    int32_t *acc = malloc(T * sizeof *acc);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *ur = u + r * cols;
        for (size_t t = 0; t < T; t++) acc[t] = 0;
        for (size_t c = 0; c < cols; c++) {
            int32_t w = ur[c];
            const int8_t *qc = qt + c * T;
            for (size_t t = 0; t < T; t++) acc[t] += w * qc[t];
        }
        for (size_t t = 0; t < T; t++) out[t * rows + r] = acc[t];
    }
    free(acc);
}

typedef void (*regime_fn)(const uint8_t *, const int8_t *, int32_t *,
                          size_t, size_t, size_t);
static regime_fn regime_kernel_fn(enum regime_kernel k) {
    switch (k) {
    case RK_ORACLE: return kern_oracle;
    case RK_DECODE: /* decode is repeat with T=1; same fn, exact */
    case RK_REPEAT: return kern_repeat;
    case RK_BLOCKED: return kern_blocked;
    case RK_BLOCKED_T: return kern_blocked_t; /* qt layout! */
    default: return kern_oracle;
    }
}

/* Entry point engine wiring would call once per tensor. */
static enum regime_kernel regime_run(const uint8_t *u, const int8_t *q,
                                     int32_t *out, size_t T, size_t rows,
                                     size_t cols) {
    enum regime_kernel k = regime_override();
    if (k == RK_NONE) k = regime_select(T, rows, cols);
    if (k == RK_NONE) return k;
    regime_kernel_fn(k)(u, q, out, T, rows, cols);
    return k;
}
#endif
