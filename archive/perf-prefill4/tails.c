// perf-prefill4 tails/small-T/dispatch (s395-s397).
// out[row*T+t] = sum_c u[row*cols+c] * q[t*cols+c]; u 0..15, q -127..127.
// Dot loop only (unpack/scales/epilogue excluded), not integrated.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dispatch.h"

#define ROWS 2048
#define COLS 1024
#define NTENS 14
#define TMAX 144

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int32_t hsum512(__m512i v) {
  __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(v),
                               _mm512_extracti64x4_epi64(v, 1));
  __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(s),
                             _mm256_extracti128_si256(s, 1));
  s2 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0x4e));
  s2 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1));
  return _mm_cvtsi128_si32(s2);
}

// One token block of width B starting at t0; out stride = T.
#define BLOCK512(B)                                                            \
  __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))             \
  static void block512_##B(const uint8_t *u, const int8_t *q, int32_t *out,    \
                           int T, int t0) {                                    \
    for (int r = 0; r < ROWS; r++) {                                           \
      __m512i acc[B];                                                          \
      for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512();             \
      const uint8_t *ur = u + (size_t)r * COLS;                                \
      for (int c = 0; c < COLS; c += 64) {                                     \
        __m512i w = _mm512_loadu_si512(ur + c);                                \
        for (int b = 0; b < B; b++)                                            \
          acc[b] = _mm512_dpbusd_epi32(                                        \
              acc[b], w,                                                       \
              _mm512_loadu_si512(q + (size_t)(t0 + b) * COLS + c));            \
      }                                                                        \
      for (int b = 0; b < B; b++)                                              \
        out[(size_t)r * T + t0 + b] = hsum512(acc[b]);                         \
    }                                                                          \
  }
BLOCK512(1)
BLOCK512(2)
BLOCK512(4)
BLOCK512(8)
BLOCK512(16)

static void per_token(const uint8_t *u, const int8_t *q, int32_t *out,
                      int T) {
  for (int t = 0; t < T; t++) block512_1(u, q, out, T, t);
}

// Greedy B16/8/4/2/1 decomposition per dispatch.h plan.
static void dispatch512(const uint8_t *u, const int8_t *q, int32_t *out,
                        int T) {
  pf_tail_plan p = pf_plan512(T);
  int t = 0;
  for (int i = 0; i < p.b16; i++, t += 16) block512_16(u, q, out, T, t);
  if (p.b8) { block512_8(u, q, out, T, t); t += 8; }
  if (p.b4) { block512_4(u, q, out, T, t); t += 4; }
  if (p.b2) { block512_2(u, q, out, T, t); t += 2; }
  if (p.b1) block512_1(u, q, out, T, t);
}

// Padded tail: round remainder up to next rung, dummy columns into
// scratch (stride 16), copy real columns out. One weight pass.
static int32_t scratch[ROWS * 16];
static void dispatch_padded(const uint8_t *u, const int8_t *q, int32_t *out,
                            int T) {
  int t = 0;
  while (T - t >= 16) { block512_16(u, q, out, T, t); t += 16; }
  int r = T - t;
  if (!r) return;
  int rung = r == 1 ? 1 : r == 2 ? 2 : r <= 4 ? 4 : r <= 8 ? 8 : 16;
  // Caller pads act rows to the rung (dummy rows discarded).
  const int8_t *qt = q + (size_t)t * COLS;
  if (rung == 1) block512_1(u, qt, scratch, 16, 0);
  else if (rung == 2) block512_2(u, qt, scratch, 16, 0);
  else if (rung == 4) block512_4(u, qt, scratch, 16, 0);
  else if (rung == 8) block512_8(u, qt, scratch, 16, 0);
  else block512_16(u, qt, scratch, 16, 0);
  for (int row = 0; row < ROWS; row++)
    memcpy(out + (size_t)row * T + t, scratch + (size_t)row * 16,
           (size_t)r * 4);
}

static int check_dispatch(void) {
  int bad = 0;
  pf_features this_host = {1, 0, 1, 1};   // s385: EVEX yes, VEX no
  pf_features vex_host = {1, 1, 0, 0};
  pf_features avx2_host = {1, 0, 0, 0};
  pf_features none = {0, 0, 0, 0};
  bad += pf_pick_prefill(this_host, 128) != PF_VNNI512_BLOCKED;
  bad += pf_pick_prefill(this_host, 1) != PF_VNNI512_1;
  bad += pf_pick_prefill(this_host, 3) != PF_VNNI512_1;
  bad += pf_pick_prefill(this_host, 4) != PF_VNNI512_BLOCKED;
  bad += pf_pad_rung(3) != 4 || pf_pad_rung(6) != 8 ||
         pf_pad_rung(12) != 0 || pf_pad_rung(8) != 0;
  bad += pf_pick_decode(this_host) != PF_VNNI256_1_EVEX;
  bad += pf_pick_prefill(vex_host, 128) != PF_VNNI256_4_VEX;
  bad += pf_pick_decode(vex_host) != PF_VNNI256_1_VEX;
  bad += pf_pick_prefill(avx2_host, 128) != PF_AVX2_4;
  bad += pf_pick_decode(avx2_host) != PF_AVX2_1;
  bad += pf_pick_prefill(none, 128) != PF_PORTABLE;
  bad += pf_pick_decode(none) != PF_PORTABLE;
  bad += pf_pick_prefill(this_host, 0) != PF_PORTABLE;
  for (int T = 1; T <= 4096; T++) {
    pf_tail_plan p = pf_plan512(T);
    bad += pf_plan_tokens(p) != T;
    bad += (p.b8 > 1 || p.b4 > 1 || p.b2 > 1 || p.b1 > 1);
  }
  printf("check dispatch bad=%d\n", bad);
  return bad;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv) {
  if (check_dispatch()) return 1;
  uint8_t *u = malloc((size_t)NTENS * ROWS * COLS);
  int8_t *q = malloc((size_t)TMAX * COLS);
  int32_t *out = malloc(((size_t)ROWS * TMAX + 64) * 4);
  int32_t *ref = malloc((size_t)ROWS * TMAX * 4);
  if (!u || !q || !out || !ref) return 2;
  uint32_t s = 1337;
  for (size_t i = 0; i < (size_t)NTENS * ROWS * COLS; i++) {
    s = s * 1664525u + 1013904223u;
    u[i] = (uint8_t)((s >> 24) & 15);
  }
  for (size_t i = 0; i < (size_t)TMAX * COLS; i++) {
    s = s * 1664525u + 1013904223u;
    q[i] = (int8_t)((int)((s >> 24) % 255) - 127);
  }

  // s395 exactness: dispatch vs per-token memcmp + scalar oracle + canary.
  const int texact[] = {1, 2, 3, 5, 7, 15, 16, 17, 31, 32,
                        33, 63, 64, 65, 127, 128, 129, 143, 144};
  int bad = 0;
  const int rows_check[] = {0, 1, ROWS - 1};
  for (size_t i = 0; i < sizeof(texact) / sizeof(texact[0]); i++) {
    int T = texact[i];
    per_token(u, q, ref, T);
    for (int k = 0; k < 64; k++) out[(size_t)ROWS * T + k] = 0x5a5a5a5a;
    memset(out, 0x5a, (size_t)ROWS * T * 4);
    dispatch512(u, q, out, T);
    if (memcmp(out, ref, (size_t)ROWS * T * 4) != 0) bad++;
    memset(out, 0x5a, (size_t)ROWS * T * 4);
    dispatch_padded(u, q, out, T);
    if (memcmp(out, ref, (size_t)ROWS * T * 4) != 0) bad++;
    for (int k = 0; k < 64; k++)
      if (out[(size_t)ROWS * T + k] != 0x5a5a5a5a) bad++;
    for (int ri = 0; ri < 3; ri++)
      for (int t = 0; t < T; t++) {
        int64_t want = 0;
        for (int c = 0; c < COLS; c++)
          want += (int64_t)u[(size_t)rows_check[ri] * COLS + c] *
                  q[(size_t)t * COLS + c];
        if (out[(size_t)rows_check[ri] * T + t] != want) bad++;
      }
    printf("check T=%d bad=%d\n", T, bad);
  }
  if (bad) { printf("EXACTNESS FAIL bad=%d\n", bad); return 1; }
  printf("ALL EXACT\n");
  if (argc > 1 && strcmp(argv[1], "--check-only") == 0) return 0;

  // s396 small T + s395 tail cost: stream14, paired per round.
  const struct { int T, rounds; } BENCH[] = {
      {1, 11}, {2, 11}, {3, 11}, {4, 11}, {6, 11}, {8, 11}, {12, 11},
      {16, 11}, {24, 11}, {32, 7}, {64, 7},
      {127, 7}, {128, 7}, {129, 7}, {143, 7}, {144, 7}};
  for (size_t bi = 0; bi < sizeof(BENCH) / sizeof(BENCH[0]); bi++) {
    int T = BENCH[bi].T, rounds = BENCH[bi].rounds;
    double ms[3][16]; // [0]=per_token [1]=dispatch [2]=padded
    for (int round = 0; round < rounds; round++)
      for (int k = 0; k < 3; k++) {
        int v = (k + round) % 3;
        double t0 = now_ms();
        for (int tn = 0; tn < NTENS; tn++)
          (v == 2 ? dispatch_padded
                  : v ? dispatch512 : per_token)(
              u + (size_t)tn * ROWS * COLS, q, out, T);
        ms[v][round] = now_ms() - t0;
      }
    double ratios[16], sorted[16];
    for (int round = 0; round < rounds; round++)
      ratios[round] = ms[0][round] / ms[1][round];
    memcpy(sorted, ms[1], sizeof(double) * rounds);
    qsort(sorted, rounds, sizeof(double), cmp_double);
    qsort(ratios, rounds, sizeof(double), cmp_double);
    double med = sorted[rounds / 2];
    double elems = (double)NTENS * ROWS * COLS * T;
    double best0 = ms[0][0], best1 = ms[1][0], best2 = ms[2][0];
    double ratios2[16];
    for (int round = 0; round < rounds; round++) {
      ratios2[round] = ms[0][round] / ms[2][round];
      if (ms[0][round] < best0) best0 = ms[0][round];
      if (ms[1][round] < best1) best1 = ms[1][round];
      if (ms[2][round] < best2) best2 = ms[2][round];
    }
    qsort(ratios2, rounds, sizeof(double), cmp_double);
    printf("bench stream14 T=%d rounds=%d dispatch_median_ms=%.3f "
           "ms_per_T=%.4f gelem_s=%.3f ratio_median=%.3f "
           "[%.3f..%.3f] ratio_best=%.3f padded_median=%.3f "
           "padded_best=%.3f\n",
           T, rounds, med, med / T, elems / med / 1e6,
           ratios[rounds / 2], ratios[0], ratios[rounds - 1],
           best0 / best1, ratios2[rounds / 2], best0 / best2);
    fflush(stdout);
  }
  return 0;
}
