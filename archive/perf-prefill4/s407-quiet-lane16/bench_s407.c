// s407: quiet lane16 rerun, epilogue priced, order pinned (from bench_epi.c s392-s394)
// excluded from the s368-s381 dot-loop ceiling. Same shape/regime.
// out[r][t] = sum_b ad[t][b]*(d[r][b]*S - dmin[r][b]*M),
// S=sum_j sc[r][sub]*dot_sub, M=sum_j mn[r][sub]*bsum[t][sub],
// sub = 32-col subblock (8 per 256 block, 32 per row).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 2048
#define COLS 1024
#define T 128
#define NTENS 28
#define NB (COLS / 256)       // 4 blocks
#define NSUB (COLS / 32)      // 32 subblocks

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

typedef struct {
  const uint8_t *u;      // [ROWS][COLS] unpacked 0..15
  const uint8_t *packed; // [ROWS][COLS/2] nibbles, low=even col
  const uint8_t *sc;     // [ROWS][NSUB] 0..63
  const uint8_t *mn;     // [ROWS][NSUB] 0..63
  const float *d;        // [ROWS][NB]
  const float *dmin;     // [ROWS][NB]
  const uint8_t *lw;     // lane layout w[g16][NB][64][16 lanes][4]
  const uint8_t *lsc;    // [g16][NB][8][16]
  const uint8_t *lmn;    // [g16][NB][8][16]
  const float *ld;       // [g16][NB][16]
  const float *ldmin;    // [g16][NB][16]
} Tens;
static const int8_t *g_q;     // [T][COLS]
static const float *g_ad;     // [T][NB]
static const int32_t *g_bsum; // [T][NSUB]
static uint8_t *g_scratch;    // [ROWS][COLS]
static volatile uint64_t g_sink;

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))

TGT static int32_t hsum256(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                            _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
  return _mm_cvtsi128_si32(s);
}
TGT static int32_t hsum512(__m512i v) {
  return hsum256(_mm256_add_epi32(_mm512_castsi512_si256(v),
                                  _mm512_extracti64x4_epi64(v, 1)));
}

// s380 dot-only ceiling, B=16, int out.
TGT static void dot16(const Tens *tn, float *out) {
  for (int tb = 0; tb < T; tb += 16)
    for (int r = 0; r < ROWS; r++) {
      __m512i acc[16];
      for (int b = 0; b < 16; b++) acc[b] = _mm512_setzero_si512();
      const uint8_t *ur = tn->u + (size_t)r * COLS;
      for (int c = 0; c < COLS; c += 64) {
        __m512i w = _mm512_loadu_si512(ur + c);
        for (int b = 0; b < 16; b++)
          acc[b] = _mm512_dpbusd_epi32(
              acc[b], w, _mm512_loadu_si512(g_q + (size_t)(tb + b) * COLS + c));
      }
      for (int b = 0; b < 16; b++)
        out[(size_t)r * T + tb + b] = (float)hsum512(acc[b]);
    }
}

// Token-blocked B with scales/epilogue. 64-col dpbusd lanes split:
// lanes 0..7 = subblock 2k, lanes 8..15 = subblock 2k+1.
#define EPI(B)                                                                 \
  TGT static void epi##B(const Tens *tn, float *out) {                         \
    for (int tb = 0; tb < T; tb += B)                                          \
      for (int r = 0; r < ROWS; r++) {                                         \
        float accf[B] = {0};                                                   \
        const uint8_t *ur = tn->u + (size_t)r * COLS;                          \
        const uint8_t *scr = tn->sc + (size_t)r * NSUB;                        \
        const uint8_t *mnr = tn->mn + (size_t)r * NSUB;                        \
        for (int blk = 0; blk < NB; blk++) {                                   \
          int32_t S[B] = {0}, M[B] = {0};                                     \
          for (int k = 0; k < 4; k++) { /* 64-col chunks in block */           \
            int c = blk * 256 + k * 64;                                        \
            int sub = blk * 8 + k * 2;                                         \
            __m512i w = _mm512_loadu_si512(ur + c);                            \
            for (int b = 0; b < B; b++) {                                      \
              __m512i acc = _mm512_dpbusd_epi32(                               \
                  _mm512_setzero_si512(), w,                                   \
                  _mm512_loadu_si512(g_q + (size_t)(tb + b) * COLS + c));      \
              int32_t lo = hsum256(_mm512_castsi512_si256(acc));               \
              int32_t hi = hsum256(_mm512_extracti64x4_epi64(acc, 1));         \
              S[b] += scr[sub] * lo + scr[sub + 1] * hi;                       \
              M[b] += mnr[sub] * g_bsum[(size_t)(tb + b) * NSUB + sub] +       \
                      mnr[sub + 1] * g_bsum[(size_t)(tb + b) * NSUB + sub + 1];\
            }                                                                  \
          }                                                                    \
          float dv = tn->d[(size_t)r * NB + blk];                              \
          float dmv = tn->dmin[(size_t)r * NB + blk];                          \
          for (int b = 0; b < B; b++)                                          \
            accf[b] += g_ad[(size_t)(tb + b) * NB + blk] *                     \
                       (dv * (float)S[b] - dmv * (float)M[b]);                 \
        }                                                                      \
        for (int b = 0; b < B; b++) out[(size_t)r * T + tb + b] = accf[b];     \
      }                                                                        \
  }
EPI(1)
EPI(8)
EPI(16)


// s407 pinned-order scalar reference: identical integer S/M to epi1,
// epilogue term=fmaf(-dmin,(float)M,d*(float)S); acc=fmaf(ad,term,acc)
// per blk ascending -- exactly the lane kernel's fnmadd/fmadd order.
static void epi1_pinned(const Tens *tn, float *out) {
  for (int t = 0; t < T; t++)
    for (int r = 0; r < ROWS; r++) {
      float accf = 0;
      const uint8_t *ur = tn->u + (size_t)r * COLS;
      const uint8_t *scr = tn->sc + (size_t)r * NSUB;
      const uint8_t *mnr = tn->mn + (size_t)r * NSUB;
      for (int blk = 0; blk < NB; blk++) {
        int32_t S = 0, M = 0;
        for (int sub = blk * 8; sub < blk * 8 + 8; sub++) {
          int32_t dot = 0;
          for (int c = 0; c < 32; c++)
            dot += (int32_t)ur[sub * 32 + c] *
                   (int32_t)g_q[(size_t)t * COLS + sub * 32 + c];
          S += scr[sub] * dot;
          M += mnr[sub] * g_bsum[(size_t)t * NSUB + sub];
        }
        float term = fmaf(-tn->dmin[(size_t)r * NB + blk], (float)M,
                          tn->d[(size_t)r * NB + blk] * (float)S);
        accf = fmaf(g_ad[(size_t)t * NB + blk], term, accf);
      }
      out[(size_t)r * T + t] = accf;
    }
}

// Nibble unpack packed -> scratch u. 32 packed bytes -> 64 u bytes:
// epi16 interleave via lo | hi<<8 (little-endian byte order).
TGT static void unpack(const Tens *tn, float *out) {
  (void)out;
  const __m512i mask = _mm512_set1_epi16(0x000f);
  for (size_t i = 0; i < (size_t)ROWS * COLS / 64; i++) {
    __m256i p = _mm256_loadu_si256((const __m256i *)(tn->packed + i * 32));
    __m512i pw = _mm512_cvtepu8_epi16(p);
    __m512i lo = _mm512_and_si512(pw, mask);
    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(pw, 4), mask);
    _mm512_storeu_si512(g_scratch + i * 64,
                        _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
  }
  g_sink += g_scratch[ROWS * COLS - 1];
}

TGT static void full16(const Tens *tn, float *out) {
  unpack(tn, out);
  Tens t2 = *tn;
  t2.u = g_scratch;
  epi16(&t2, out);
}

// Lane=row epilogue (s337 decode repack layout): scales vectorized
// across 16 rows, no hsum. Act chunk broadcast per token.
#define LANE(B)                                                                \
  TGT static void lane##B(const Tens *tn, float *out) {                        \
    for (int tb = 0; tb < T; tb += B)                                          \
      for (int g = 0; g < ROWS / 16; g++) {                                    \
        __m512 accf[B];                                                        \
        for (int b = 0; b < B; b++) accf[b] = _mm512_setzero_ps();             \
        for (int blk = 0; blk < NB; blk++) {                                   \
          __m512i S[B], M[B];                                                  \
          for (int b = 0; b < B; b++) {                                        \
            S[b] = _mm512_setzero_si512();                                     \
            M[b] = _mm512_setzero_si512();                                     \
          }                                                                    \
          size_t gb = (size_t)g * NB + blk;                                    \
          for (int j = 0; j < 8; j++) {                                        \
            __m512i acc[B];                                                    \
            for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512();       \
            for (int chunk = 0; chunk < 8; chunk++) {                          \
              int gc = j * 8 + chunk;                                          \
              __m512i w = _mm512_loadu_si512(tn->lw + (gb * 64 + gc) * 64);    \
              for (int b = 0; b < B; b++) {                                    \
                int32_t qc;                                                    \
                memcpy(&qc, g_q + (size_t)(tb + b) * COLS + blk * 256 +        \
                                gc * 4, 4);                                    \
                acc[b] = _mm512_dpbusd_epi32(acc[b], w,                        \
                                             _mm512_set1_epi32(qc));           \
              }                                                                \
            }                                                                  \
            __m512i scale = _mm512_cvtepu8_epi32(_mm_loadu_si128(              \
                (const __m128i *)(tn->lsc + (gb * 8 + j) * 16)));              \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(               \
                (const __m128i *)(tn->lmn + (gb * 8 + j) * 16)));              \
            int sub = blk * 8 + j;                                             \
            for (int b = 0; b < B; b++) {                                      \
              S[b] = _mm512_add_epi32(S[b], _mm512_mullo_epi32(scale, acc[b]));\
              M[b] = _mm512_add_epi32(                                         \
                  M[b], _mm512_mullo_epi32(                                    \
                            minv, _mm512_set1_epi32(                           \
                                      g_bsum[(size_t)(tb + b) * NSUB + sub])));\
            }                                                                  \
          }                                                                    \
          __m512 dvec = _mm512_loadu_ps(tn->ld + gb * 16);                     \
          __m512 dmvec = _mm512_loadu_ps(tn->ldmin + gb * 16);                 \
          for (int b = 0; b < B; b++) {                                        \
            __m512 term = _mm512_fnmadd_ps(                                    \
                dmvec, _mm512_cvtepi32_ps(M[b]),                               \
                _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[b])));                \
            accf[b] = _mm512_fmadd_ps(                                         \
                _mm512_set1_ps(g_ad[(size_t)(tb + b) * NB + blk]), term,       \
                accf[b]);                                                      \
          }                                                                    \
        }                                                                      \
        for (int b = 0; b < B; b++) {                                          \
          float tmp[16];                                                       \
          _mm512_storeu_ps(tmp, accf[b]);                                      \
          for (int lane = 0; lane < 16; lane++)                                \
            out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[lane];             \
        }                                                                      \
      }                                                                        \
  }
LANE(8)
LANE(16)

typedef void (*kern)(const Tens *, float *);
static const struct { const char *name; kern fn; } VARIANTS[] = {
    {"epi1", epi1}, {"dot16", dot16}, {"unpack", unpack},
    {"lane8", lane8}, {"lane16", lane16},
};
#define NV (int)(sizeof(VARIANTS) / sizeof(VARIANTS[0]))

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static uint32_t rng_state = 1337;
static uint32_t rnd(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state >> 24;
}

int main(void) {
  Tens *tens = malloc(sizeof(Tens) * NTENS);
  float *out = malloc((size_t)ROWS * T * 4);
  float *ref = malloc((size_t)ROWS * T * 4);
  int8_t *q = malloc((size_t)T * COLS);
  float *ad = malloc((size_t)T * NB * 4);
  int32_t *bsum = malloc((size_t)T * NSUB * 4);
  g_scratch = malloc((size_t)ROWS * COLS);
  if (!tens || !out || !ref || !q || !ad || !bsum || !g_scratch) return 2;
  for (int tn = 0; tn < NTENS; tn++) {
    uint8_t *u = malloc((size_t)ROWS * COLS);
    uint8_t *packed = malloc((size_t)ROWS * COLS / 2);
    uint8_t *sc = malloc((size_t)ROWS * NSUB);
    uint8_t *mn = malloc((size_t)ROWS * NSUB);
    float *d = malloc((size_t)ROWS * NB * 4);
    float *dmin = malloc((size_t)ROWS * NB * 4);
    if (!u || !packed || !sc || !mn || !d || !dmin) return 2;
    for (size_t i = 0; i < (size_t)ROWS * COLS; i++) u[i] = rnd() & 15;
    for (size_t i = 0; i < (size_t)ROWS * COLS / 2; i++)
      packed[i] = u[2 * i] | (u[2 * i + 1] << 4);
    for (size_t i = 0; i < (size_t)ROWS * NSUB; i++) {
      sc[i] = rnd() & 63;
      mn[i] = rnd() & 63;
    }
    for (size_t i = 0; i < (size_t)ROWS * NB; i++) {
      d[i] = 0.001f * (1 + (rnd() & 15));
      dmin[i] = 0.001f * (1 + (rnd() & 15));
    }
    uint8_t *lw = malloc((size_t)ROWS * COLS);
    uint8_t *lsc = malloc((size_t)ROWS * NSUB);
    uint8_t *lmn = malloc((size_t)ROWS * NSUB);
    float *ld = malloc((size_t)ROWS * NB * 4);
    float *ldmin = malloc((size_t)ROWS * NB * 4);
    if (!lw || !lsc || !lmn || !ld || !ldmin) return 2;
    for (int g = 0; g < ROWS / 16; g++)
      for (int blk = 0; blk < NB; blk++) {
        size_t gb = (size_t)g * NB + blk;
        for (int gc = 0; gc < 64; gc++)
          for (int lane = 0; lane < 16; lane++)
            memcpy(lw + (gb * 64 + gc) * 64 + lane * 4,
                   u + (size_t)(g * 16 + lane) * COLS + blk * 256 + gc * 4, 4);
        for (int j = 0; j < 8; j++)
          for (int lane = 0; lane < 16; lane++) {
            lsc[(gb * 8 + j) * 16 + lane] =
                sc[(size_t)(g * 16 + lane) * NSUB + blk * 8 + j];
            lmn[(gb * 8 + j) * 16 + lane] =
                mn[(size_t)(g * 16 + lane) * NSUB + blk * 8 + j];
          }
        for (int lane = 0; lane < 16; lane++) {
          ld[gb * 16 + lane] = d[(size_t)(g * 16 + lane) * NB + blk];
          ldmin[gb * 16 + lane] = dmin[(size_t)(g * 16 + lane) * NB + blk];
        }
      }
    tens[tn] = (Tens){u, packed, sc, mn, d, dmin, lw, lsc, lmn, ld, ldmin};
  }
  for (size_t i = 0; i < (size_t)T * COLS; i++)
    q[i] = (int8_t)((int)(rnd() % 255) - 127);
  for (size_t i = 0; i < (size_t)T * NB; i++)
    ad[i] = 0.01f * (1 + (rnd() & 7));
  for (int t = 0; t < T; t++)
    for (int sub = 0; sub < NSUB; sub++) {
      int s = 0;
      for (int c = 0; c < 32; c++) s += q[(size_t)t * COLS + sub * 32 + c];
      bsum[(size_t)t * NSUB + sub] = s;
    }
  g_q = q; g_ad = ad; g_bsum = bsum;

  // Exactness on tensor 0.
  epi1(&tens[0], ref);
  int bad = 0;
  const kern epi_kerns[] = {lane8, lane16};
  const char *epi_names[] = {"lane8", "lane16"};
  for (int v = 0; v < 2; v++) {
    memset(out, 0x5a, (size_t)ROWS * T * 4);
    epi_kerns[v](&tens[0], out);
    int b = memcmp(out, ref, (size_t)ROWS * T * 4) != 0;
    double md = 0;
    for (size_t i = 0; i < (size_t)ROWS * T; i++) {
      double dd = fabs((double)out[i] - ref[i]);
      if (dd > md) md = dd;
    }
    printf("check %s bitwise_vs_epi1=%s max_abs_diff=%.3g\n", epi_names[v],
           b ? "DIFF" : "OK", md);
    bad += (md > 1e-3);
  }
  {
    float *pin = malloc((size_t)ROWS * T * 4);
    float *out2 = malloc((size_t)ROWS * T * 4);
    if (!pin || !out2) return 2;
    epi1_pinned(&tens[0], pin);
    const kern lk[] = {lane8, lane16};
    const char *ln[] = {"lane8", "lane16"};
    for (int v = 0; v < 2; v++) {
      memset(out, 0x5a, (size_t)ROWS * T * 4);
      lk[v](&tens[0], out);
      int b = memcmp(out, pin, (size_t)ROWS * T * 4) != 0;
      double md = 0;
      for (size_t i = 0; i < (size_t)ROWS * T; i++) {
        double dd = fabs((double)out[i] - pin[i]);
        if (dd > md) md = dd;
      }
      printf("check %s bitwise_vs_pinned=%s max_abs_diff=%.3g\n", ln[v],
             b ? "DIFF" : "OK", md);
      bad += b;
    }
    lane16(&tens[0], out);
    lane16(&tens[0], out2);
    int db = memcmp(out, out2, (size_t)ROWS * T * 4) != 0;
    printf("check lane16_repeat bitwise=%s\n", db ? "DIFF" : "OK");
    bad += db;
    double pd = 0;
    for (size_t i = 0; i < (size_t)ROWS * T; i++) {
      double dd = fabs((double)pin[i] - ref[i]);
      if (dd > pd) pd = dd;
    }
    printf("check pinned_vs_epi1 max_abs_diff=%.3g\n", pd);
    free(pin); free(out2);
  }
  unpack(&tens[0], out);
  int ub = memcmp(g_scratch, tens[0].u, (size_t)ROWS * COLS) != 0;
  printf("check unpack memcmp=%s\n", ub ? "DIFF" : "OK");
  bad += ub;
  double maxdiff = 0;
  const int rows_check[] = {0, 1, ROWS - 1};
  for (int ri = 0; ri < 3; ri++) {
    int r = rows_check[ri];
    for (int t = 0; t < T; t++) {
      double want = 0;
      for (int blk = 0; blk < NB; blk++) {
        int64_t S = 0, M = 0;
        for (int j = 0; j < 8; j++) {
          int sub = blk * 8 + j;
          int64_t dot = 0;
          for (int c = 0; c < 32; c++)
            dot += (int64_t)tens[0].u[(size_t)r * COLS + sub * 32 + c] *
                   q[(size_t)t * COLS + sub * 32 + c];
          S += (int64_t)tens[0].sc[(size_t)r * NSUB + sub] * dot;
          M += (int64_t)tens[0].mn[(size_t)r * NSUB + sub] *
               bsum[(size_t)t * NSUB + sub];
        }
        want += (double)ad[(size_t)t * NB + blk] *
                ((double)tens[0].d[(size_t)r * NB + blk] * (double)S -
                 (double)tens[0].dmin[(size_t)r * NB + blk] * (double)M);
      }
      double diff = fabs(want - ref[(size_t)r * T + t]);
      if (diff > maxdiff) maxdiff = diff;
    }
  }
  printf("check oracle_f64 max_abs_diff=%.3g\n", maxdiff);
  if (bad || maxdiff > 1e-3) { printf("EXACTNESS FAIL\n"); return 1; }
  printf("ALL EXACT\n");

  // Stream regime, interleaved rounds, paired vs epi1 (index 0).
  const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 5;
  double ms[16][16];
  for (int round = 0; round < rounds; round++)
    for (int k = 0; k < NV; k++) {
      int v = (k + round) % NV;
      double t0 = now_ms();
      for (int tn = 0; tn < NTENS; tn++) VARIANTS[v].fn(&tens[tn], out);
      ms[v][round] = now_ms() - t0;
    }
  for (int v = 0; v < NV; v++) {
    printf("rounds_ms variant=%s", VARIANTS[v].name);
    for (int round = 0; round < rounds; round++) printf(" %.1f", ms[v][round]);
    printf("\n");
  }
  double elems = (double)NTENS * ROWS * COLS * T;
  for (int v = 0; v < NV; v++) {
    double sorted[16], ratios[16];
    memcpy(sorted, ms[v], sizeof(double) * rounds);
    qsort(sorted, rounds, sizeof(double), cmp_double);
    for (int round = 0; round < rounds; round++)
      ratios[round] = ms[0][round] / ms[v][round];
    qsort(ratios, rounds, sizeof(double), cmp_double);
    double med = sorted[rounds / 2];
    printf("bench stream variant=%s rounds=%d median_ms=%.3f gelem_s=%.3f "
           "paired_vs_epi1=%.3f [%.3f..%.3f]\n",
           VARIANTS[v].name, rounds, med, elems / med / 1e6,
           ratios[rounds / 2], ratios[0], ratios[rounds - 1]);
  }
  // Derived paired medians (same-round ratios of times).
  const struct { const char *name; int num, den; } DERIVED[] = {
      {"lane16_time_over_dot16", 4, 1}, {"lane8_time_over_dot16", 3, 1},
      {"unpack_time_over_lane16", 2, 4}, {"lane16_time_over_epi1", 4, 0},
      {"lane16_time_over_lane8", 4, 3},
  };
  for (int i = 0; i < 5; i++) {
    double ratios[16];
    for (int round = 0; round < rounds; round++)
      ratios[round] = ms[DERIVED[i].num][round] / ms[DERIVED[i].den][round];
    qsort(ratios, rounds, sizeof(double), cmp_double);
    printf("derived %s paired_median=%.3f [%.3f..%.3f]\n", DERIVED[i].name,
           ratios[rounds / 2], ratios[0], ratios[rounds - 1]);
  }
  printf("sink=%llu\n", (unsigned long long)g_sink);
  return 0;
}
