// perf-prefill4: VNNI token-blocked matmat dot-loop spike (s368-s370).
// out[row*T+t] = sum_c u[row*cols+c] * q[t*cols+c]; u in 0..15, q in -127..127.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 2048
#define COLS 1024
#define T 128
#define NTENS 28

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

__attribute__((target("avx2,avxvnni")))
static int32_t hsum256(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                            _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
  return _mm_cvtsi128_si32(s);
}

// Per-token baseline: weight row reloaded for every token.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void vnni512_1(const uint8_t *u, const int8_t *q, int32_t *out) {
  for (int t = 0; t < T; t++)
    for (int r = 0; r < ROWS; r++) {
      __m512i acc = _mm512_setzero_si512();
      const uint8_t *ur = u + (size_t)r * COLS;
      const int8_t *qt = q + (size_t)t * COLS;
      for (int c = 0; c < COLS; c += 64)
        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(ur + c),
                                  _mm512_loadu_si512(qt + c));
      out[(size_t)r * T + t] = hsum512(acc);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void vnni256_1(const uint8_t *u, const int8_t *q, int32_t *out) {
  for (int t = 0; t < T; t++)
    for (int r = 0; r < ROWS; r++) {
      __m256i acc = _mm256_setzero_si256();
      const uint8_t *ur = u + (size_t)r * COLS;
      const int8_t *qt = q + (size_t)t * COLS;
      for (int c = 0; c < COLS; c += 32)
        acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256((const __m256i *)(ur + c)),
                                  _mm256_loadu_si256((const __m256i *)(qt + c)));
      out[(size_t)r * T + t] = hsum256(acc);
    }
}

// Token-blocked: one weight load feeds B dpbusd chains.
#define BLOCKED512(B)                                                          \
  __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))             \
  static void vnni512_##B(const uint8_t *u, const int8_t *q, int32_t *out) {   \
    for (int tb = 0; tb < T; tb += B)                                          \
      for (int r = 0; r < ROWS; r++) {                                         \
        __m512i acc[B];                                                        \
        for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512();           \
        const uint8_t *ur = u + (size_t)r * COLS;                              \
        for (int c = 0; c < COLS; c += 64) {                                   \
          __m512i w = _mm512_loadu_si512(ur + c);                              \
          for (int b = 0; b < B; b++)                                          \
            acc[b] = _mm512_dpbusd_epi32(                                      \
                acc[b], w,                                                     \
                _mm512_loadu_si512(q + (size_t)(tb + b) * COLS + c));          \
        }                                                                      \
        for (int b = 0; b < B; b++)                                            \
          out[(size_t)r * T + tb + b] = hsum512(acc[b]);                       \
      }                                                                        \
  }
BLOCKED512(4)
BLOCKED512(8)
BLOCKED512(16)

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void vnni256_4(const uint8_t *u, const int8_t *q, int32_t *out) {
  for (int tb = 0; tb < T; tb += 4)
    for (int r = 0; r < ROWS; r++) {
      __m256i acc[4];
      for (int b = 0; b < 4; b++) acc[b] = _mm256_setzero_si256();
      const uint8_t *ur = u + (size_t)r * COLS;
      for (int c = 0; c < COLS; c += 32) {
        __m256i w = _mm256_loadu_si256((const __m256i *)(ur + c));
        for (int b = 0; b < 4; b++)
          acc[b] = _mm256_dpbusd_epi32(
              acc[b], w,
              _mm256_loadu_si256((const __m256i *)(q + (size_t)(tb + b) * COLS + c)));
      }
      for (int b = 0; b < 4; b++)
        out[(size_t)r * T + tb + b] = hsum256(acc[b]);
    }
}

__attribute__((target("avx2")))
static void avx2_4(const uint8_t *u, const int8_t *q, int32_t *out) {
  const __m256i ones = _mm256_set1_epi16(1);
  for (int tb = 0; tb < T; tb += 4)
    for (int r = 0; r < ROWS; r++) {
      __m256i acc[4];
      for (int b = 0; b < 4; b++) acc[b] = _mm256_setzero_si256();
      const uint8_t *ur = u + (size_t)r * COLS;
      for (int c = 0; c < COLS; c += 32) {
        __m256i w = _mm256_loadu_si256((const __m256i *)(ur + c));
        for (int b = 0; b < 4; b++) {
          __m256i p = _mm256_maddubs_epi16(
              w, _mm256_loadu_si256((const __m256i *)(q + (size_t)(tb + b) * COLS + c)));
          acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(p, ones));
        }
      }
      for (int b = 0; b < 4; b++)
        out[(size_t)r * T + tb + b] = hsum256(acc[b]);
    }
}

typedef void (*kern)(const uint8_t *, const int8_t *, int32_t *);
static const struct { const char *name; kern fn; } VARIANTS[] = {
    {"vnni512_1", vnni512_1}, {"vnni256_1", vnni256_1},
    {"vnni512_4", vnni512_4}, {"vnni512_8", vnni512_8},
    {"vnni512_16", vnni512_16},
    {"vnni256_4", vnni256_4}, {"avx2_4", avx2_4},
};
#define NV (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]))

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(void) {
  uint8_t *u = malloc((size_t)NTENS * ROWS * COLS);
  int8_t *q = malloc((size_t)T * COLS);
  int32_t *out = malloc((size_t)ROWS * T * 4);
  int32_t *ref = malloc((size_t)ROWS * T * 4);
  if (!u || !q || !out || !ref) return 2;
  uint32_t s = 1337;
  for (size_t i = 0; i < (size_t)NTENS * ROWS * COLS; i++) {
    s = s * 1664525u + 1013904223u;
    u[i] = (uint8_t)((s >> 24) & 15);
  }
  for (size_t i = 0; i < (size_t)T * COLS; i++) {
    s = s * 1664525u + 1013904223u;
    q[i] = (int8_t)((int)((s >> 24) % 255) - 127);
  }

  // Exactness vs scalar oracle + full memcmp vs vnni512_1.
  vnni512_1(u, q, ref);
  int bad = 0;
  const int rows_check[] = {0, 1, ROWS - 1};
  for (int v = 0; v < NV; v++) {
    memset(out, 0x5a, (size_t)ROWS * T * 4);
    VARIANTS[v].fn(u, q, out);
    if (memcmp(out, ref, (size_t)ROWS * T * 4) != 0) bad++;
    for (int ri = 0; ri < 3; ri++)
      for (int t = 0; t < T; t++) {
        int64_t want = 0;
        for (int c = 0; c < COLS; c++)
          want += (int64_t)u[(size_t)rows_check[ri] * COLS + c] *
                  q[(size_t)t * COLS + c];
        if (out[(size_t)rows_check[ri] * T + t] != want) bad++;
      }
    printf("check %s bad=%d\n", VARIANTS[v].name, bad);
  }
  if (bad) { printf("EXACTNESS FAIL bad=%d\n", bad); return 1; }
  printf("ALL EXACT\n");

  const struct { const char *name; int ntens; int rounds; } REGIMES[] = {
      {"cache", 1, 11}, {"stream", NTENS, 5}};
  for (int rg = 0; rg < 2; rg++) {
    double ms[16][16]; // [variant][round]
    for (int round = 0; round < REGIMES[rg].rounds; round++)
      for (int k = 0; k < NV; k++) {
        int v = (k + round) % NV; // rotate order
        double t0 = now_ms();
        for (int tn = 0; tn < REGIMES[rg].ntens; tn++)
          VARIANTS[v].fn(u + (size_t)tn * ROWS * COLS, q, out);
        ms[v][round] = now_ms() - t0;
      }
    double elems = (double)REGIMES[rg].ntens * ROWS * COLS * T;
    for (int v = 0; v < NV; v++) {
      double sorted[16], ratios[16];
      memcpy(sorted, ms[v], sizeof(double) * REGIMES[rg].rounds);
      qsort(sorted, REGIMES[rg].rounds, sizeof(double), cmp_double);
      for (int round = 0; round < REGIMES[rg].rounds; round++)
        ratios[round] = ms[0][round] / ms[v][round];
      qsort(ratios, REGIMES[rg].rounds, sizeof(double), cmp_double);
      double med = sorted[REGIMES[rg].rounds / 2];
      double rmed = ratios[REGIMES[rg].rounds / 2];
      printf("bench %s variant=%s rounds=%d median_ms=%.3f gelem_s=%.3f "
             "paired_vs_vnni512_1=%.3f [%.3f..%.3f]\n",
             REGIMES[rg].name, VARIANTS[v].name, REGIMES[rg].rounds, med,
             elems / med / 1e6, rmed, ratios[0],
             ratios[REGIMES[rg].rounds - 1]);
    }
  }
  return 0;
}
