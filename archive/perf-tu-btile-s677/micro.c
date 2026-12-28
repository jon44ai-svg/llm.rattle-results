/* s677 micro: B-tile / register fix vs current TU LANE(B) form.
 * Standalone reimplementation of engine-v20-vnni vnni_prefill.c
 * LANE(B) (UNPROVED foreign-C surface). No engine change.
 * Bitwise-exact gate vs B16 + scalar oracle. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn;
  float *d, *dmin;
} Mat;

static uint64_t rng_state = 0x2545f4914f6cdd1dULL;
static uint32_t rnd(void) {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (uint32_t)(rng_state >> 32);
}
static void *xalloc(size_t n) {
  void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
  if (!p) { fprintf(stderr, "oom\n"); exit(1); }
  return p;
}
static Mat *mat_new(int type, int rows, int cols) {
  Mat *m = calloc(1, sizeof *m);
  m->type = type; m->rows = rows; m->cols = cols;
  m->blocks = cols / 256;
  int J = type == 4 ? 8 : 16;
  size_t gb = (size_t)(rows / 16) * m->blocks;
  m->w = xalloc((size_t)rows * cols);
  m->sc = xalloc(gb * J * 16);
  m->mn = type == 4 ? xalloc(gb * 8 * 16) : NULL;
  m->d = xalloc(gb * 16 * 4);
  m->dmin = type == 4 ? xalloc(gb * 16 * 4) : NULL;
  uint8_t umax = type == 4 ? 15 : 63;
  for (size_t i = 0; i < (size_t)rows * cols; i++)
    m->w[i] = rnd() % (umax + 1);
  for (size_t i = 0; i < gb * J * 16; i++)
    m->sc[i] = type == 4 ? rnd() % 64 : (uint8_t)(rnd() % 64 - 32);
  if (m->mn) for (size_t i = 0; i < gb * 8 * 16; i++) m->mn[i] = rnd() % 64;
  for (size_t i = 0; i < gb * 16; i++) {
    m->d[i] = 0.001f + (rnd() % 1000) * 1e-5f;
    if (m->dmin) m->dmin[i] = 0.0005f + (rnd() % 1000) * 5e-6f;
  }
  return m;
}
static void mat_free(Mat *m) {
  free(m->w); free(m->sc); free(m->mn); free(m->d);
  free(m->dmin); free(m);
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"), noinline))

/* LANE(B) as shipped; NOM=1: M[B] recomputed in epilogue (Q4),
 * not live in j-loop. NOACCF=1: accf[B] in stack array. */
#define LANE(NAME, B, NOM, NOACCF)                                     \
  TGT static void NAME(Mat *m, const int8_t *qs, const float *ad,      \
                       int T, int tb, float *out) {                    \
    const int J = m->type == 4 ? 8 : 16;                               \
    const int C = m->type == 4 ? 8 : 4;                                \
    int bsum[B][64][16];                                               \
    for (int b = 0; b < B; b++)                                        \
      for (int blk = 0; blk < m->blocks; blk++)                        \
        for (int j = 0; j < 16; j++) {                                 \
          int s = 0;                                                   \
          const int8_t *qp = qs + (size_t)(tb + b) * m->cols +         \
                             blk * 256 + j * 16;                       \
          for (int k = 0; k < 16; k++) s += qp[k];                     \
          bsum[b][blk][j] = s;                                         \
        }                                                              \
    for (int g = 0; g < m->rows / 16; g++) {                           \
      __m512 accf[B];                                                  \
      float accf_mem[B][16];                                           \
      for (int b = 0; b < B; b++) {                                    \
        accf[b] = _mm512_setzero_ps();                                 \
        if (NOACCF) _mm512_storeu_ps(accf_mem[b], accf[b]);            \
      }                                                                \
      for (int blk = 0; blk < m->blocks; blk++) {                      \
        size_t gb = (size_t)g * m->blocks + blk;                       \
        __m512i S[B], M[B];                                            \
        for (int b = 0; b < B; b++) {                                  \
          S[b] = _mm512_setzero_si512();                               \
          M[b] = _mm512_setzero_si512();                               \
        }                                                              \
        for (int j = 0; j < J; j++) {                                  \
          __m512i acc[B];                                              \
          for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512(); \
          for (int chunk = 0; chunk < C; chunk++) {                    \
            int gc = j * C + chunk;                                    \
            __m512i w = _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64); \
            for (int b = 0; b < B; b++) {                              \
              int32_t qc;                                              \
              memcpy(&qc, qs + (size_t)(tb + b) * m->cols +            \
                              blk * 256 + gc * 4, 4);                  \
              acc[b] = _mm512_dpbusd_epi32(acc[b], w,                  \
                                           _mm512_set1_epi32(qc));     \
            }                                                          \
          }                                                            \
          if (m->type == 4) {                                          \
            __m512i scale = _mm512_cvtepu8_epi32(_mm_loadu_si128(      \
                (const __m128i *)(m->sc + (gb * J + j) * 16)));        \
            if (NOM) {                                                 \
              for (int b = 0; b < B; b++)                              \
                S[b] = _mm512_add_epi32(                               \
                    S[b], _mm512_mullo_epi32(scale, acc[b]));          \
            } else {                                                   \
              __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(     \
                  (const __m128i *)(m->mn + (gb * 8 + j) * 16)));      \
              for (int b = 0; b < B; b++) {                            \
                int bs = bsum[b][blk][2 * j] + bsum[b][blk][2 * j + 1]; \
                S[b] = _mm512_add_epi32(                               \
                    S[b], _mm512_mullo_epi32(scale, acc[b]));          \
                M[b] = _mm512_add_epi32(                               \
                    M[b], _mm512_mullo_epi32(minv,                     \
                                             _mm512_set1_epi32(bs)));  \
              }                                                        \
            }                                                          \
          } else {                                                     \
            __m512i scale = _mm512_cvtepi8_epi32(_mm_loadu_si128(      \
                (const __m128i *)(m->sc + (gb * J + j) * 16)));        \
            for (int b = 0; b < B; b++)                                \
              S[b] = _mm512_add_epi32(                                 \
                  S[b], _mm512_mullo_epi32(                            \
                      scale, _mm512_sub_epi32(                         \
                          acc[b], _mm512_set1_epi32(                   \
                                      32 * bsum[b][blk][j]))));        \
          }                                                            \
        }                                                              \
        if (NOM && m->type == 4) {                                     \
          for (int b = 0; b < B; b++) M[b] = _mm512_setzero_si512();   \
          for (int j = 0; j < 8; j++) {                                \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(       \
                (const __m128i *)(m->mn + (gb * 8 + j) * 16)));        \
            for (int b = 0; b < B; b++) {                              \
              int bs = bsum[b][blk][2 * j] + bsum[b][blk][2 * j + 1];  \
              M[b] = _mm512_add_epi32(                                 \
                  M[b], _mm512_mullo_epi32(minv,                       \
                                           _mm512_set1_epi32(bs)));    \
            }                                                          \
          }                                                            \
        }                                                              \
        __m512 dvec = _mm512_loadu_ps(m->d + gb * 16);                 \
        for (int b = 0; b < B; b++) {                                  \
          __m512 adv = _mm512_set1_ps(                                 \
              ad[(size_t)(tb + b) * m->blocks + blk]);                 \
          __m512 term = m->type == 4                                   \
              ? _mm512_mul_ps(adv, _mm512_sub_ps(                      \
                    _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[b])),     \
                    _mm512_mul_ps(_mm512_loadu_ps(m->dmin + gb * 16),  \
                                  _mm512_cvtepi32_ps(M[b]))))          \
              : _mm512_mul_ps(_mm512_mul_ps(adv, dvec),                \
                              _mm512_cvtepi32_ps(S[b]));               \
          if (NOACCF) {                                                \
            __m512 cur = _mm512_loadu_ps(accf_mem[b]);                 \
            _mm512_storeu_ps(accf_mem[b], _mm512_add_ps(cur, term));   \
          } else {                                                     \
            accf[b] = _mm512_add_ps(accf[b], term);                    \
          }                                                            \
        }                                                              \
      }                                                                \
      for (int b = 0; b < B; b++) {                                    \
        float tmp[16];                                                 \
        if (NOACCF) memcpy(tmp, accf_mem[b], 64);                      \
        else _mm512_storeu_ps(tmp, accf[b]);                           \
        for (int lane = 0; lane < 16; lane++)                          \
          out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[lane];       \
      }                                                                \
    }                                                                  \
  }
LANE(lane16, 16, 0, 0)
LANE(lane8, 8, 0, 0)
LANE(lane4, 4, 0, 0)
LANE(lane2, 2, 0, 0)
LANE(lane1, 1, 0, 0)
LANE(lane16nom, 16, 1, 0)
LANE(lane16noaccf, 16, 0, 1)
LANE(lane8nom, 8, 1, 0)

typedef void (*Lane)(Mat *, const int8_t *, const float *, int, int, float *);
static const struct { const char *name; Lane fn; int B, q4only; } VARIANTS[] = {
  {"B16", lane16, 16, 0}, {"B8", lane8, 8, 0}, {"B4", lane4, 4, 0},
  {"B2", lane2, 2, 0}, {"B1", lane1, 1, 0},
  {"B16-nom", lane16nom, 16, 1}, {"B16-noaccf", lane16noaccf, 16, 0},
  {"B8-nom", lane8nom, 8, 1},
};
#define NV (sizeof(VARIANTS) / sizeof(VARIANTS[0]))

static void run_var(int v, Mat *m, const int8_t *qs, const float *ad,
                    int T, float *out) {
  for (int tb = 0; tb < T; tb += VARIANTS[v].B)
    VARIANTS[v].fn(m, qs, ad, T, tb, out);
}

/* scalar oracle, one token column t, same association */
static void oracle(Mat *m, const int8_t *qs, const float *ad, int T,
                   float *out) {
  int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  for (int t = 0; t < T; t++)
    for (int r = 0; r < m->rows; r++) {
      int g = r / 16, lane = r % 16;
      float outv = 0.0f;
      for (int b = 0; b < m->blocks; b++) {
        size_t gb = (size_t)g * m->blocks + b;
        int S = 0, M = 0;
        for (int j = 0; j < J; j++) {
          int acc = 0;
          for (int chunk = 0; chunk < C; chunk++) {
            int gc = j * C + chunk;
            for (int k = 0; k < 4; k++)
              acc += (int)m->w[(gb * 64 + gc) * 64 + lane * 4 + k] *
                     (int)qs[(size_t)t * m->cols + b * 256 + gc * 4 + k];
          }
          if (m->type == 4) {
            int bs = 0;
            for (int k = 0; k < 32; k++)
              bs += qs[(size_t)t * m->cols + b * 256 + j * 32 + k];
            S += (int)m->sc[(gb * J + j) * 16 + lane] * acc;
            M += (int)m->mn[(gb * 8 + j) * 16 + lane] * bs;
          } else {
            int bs = 0;
            for (int k = 0; k < 16; k++)
              bs += qs[(size_t)t * m->cols + b * 256 + j * 16 + k];
            S += (int)(int8_t)m->sc[(gb * J + j) * 16 + lane] *
                 (acc - 32 * bs);
          }
        }
        float term = m->type == 4
            ? ad[(size_t)t * m->blocks + b] *
                  (m->d[gb * 16 + lane] * (float)S -
                   m->dmin[gb * 16 + lane] * (float)M)
            : (ad[(size_t)t * m->blocks + b] * m->d[gb * 16 + lane]) *
                  (float)S;
        outv += term;
      }
      out[(size_t)r * T + t] = outv;
    }
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *v, int n) {
  qsort(v, n, sizeof(double), cmp_d);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx512vnni") ||
      !__builtin_cpu_supports("avx512bw")) {
    printf("SKIP no avx512-vnni\n");
    return 0;
  }
  int rounds = argc > 1 ? atoi(argv[1]) : 9;
  int bad = 0;
  for (int type = 4; type <= 6; type += 2) {
    Mat *m = mat_new(type, 32, 512);
    int T = 16;
    int8_t *qs = xalloc((size_t)T * 512);
    float *ad = xalloc((size_t)T * 2 * 4);
    float *o1 = xalloc((size_t)32 * T * 4), *o2 = xalloc((size_t)32 * T * 4);
    for (int i = 0; i < T * 512; i++) qs[i] = (int8_t)(rnd() % 255 - 127);
    for (int i = 0; i < T * 2; i++) ad[i] = 0.01f + (i % 7) * 0.001f;
    oracle(m, qs, ad, T, o1);
    run_var(0, m, qs, ad, T, o2);
    int b = memcmp(o1, o2, (size_t)32 * T * 4) != 0;
    printf("oracle Q%d bad=%d\n", type, b);
    bad += b;
    free(qs); free(ad); free(o1); free(o2); mat_free(m);
  }
  struct Shape { const char *name; int type, rows, cols; } shapes[] = {
    {"q4_gate_3072x1024", 4, 3072, 1024},
    {"q4_q_2048x1024", 4, 2048, 1024},
    {"q6_down_1024x3072", 6, 1024, 3072},
  };
  int NS = 3;
  int Ts[] = {128, 32, 512};
  int nT = rounds == 128 ? 1 : 3; /* argv 128: T128 confirm only */
  double base_med[3], speed_med[3][8]; /* T=128 aggregate inputs */
  printf("{\n \"cells\": [\n");
  int first = 1;
  for (int ti = 0; ti < nT; ti++) {
    int T = Ts[ti];
    for (int s = 0; s < NS; s++) {
      Mat *m = mat_new(shapes[s].type, shapes[s].rows, shapes[s].cols);
      int8_t *qs = xalloc((size_t)T * shapes[s].cols);
      float *ad = xalloc((size_t)T * m->blocks * 4);
      float *o1 = xalloc((size_t)shapes[s].rows * T * 4);
      float *o2 = xalloc((size_t)shapes[s].rows * T * 4);
      for (size_t i = 0; i < (size_t)T * shapes[s].cols; i++)
        qs[i] = (int8_t)(rnd() % 255 - 127);
      for (int i = 0; i < T * m->blocks; i++) ad[i] = 0.01f + (i % 13) * 0.0007f;
      run_var(0, m, qs, ad, T, o1);
      for (size_t v = 0; v < NV; v++) {
        if (VARIANTS[v].q4only && shapes[s].type != 4) continue;
        memset(o2, 0xa5, (size_t)shapes[s].rows * T * 4);
        run_var(v, m, qs, ad, T, o2);
        int b = memcmp(o1, o2, (size_t)shapes[s].rows * T * 4) != 0;
        if (b) printf("EXACT-FAIL %s T%d %s\n", shapes[s].name, T,
                      VARIANTS[v].name);
        bad += b;
      }
      int pairs = T == 128 ? 61 : T == 32 ? 121 : 21;
      if (rounds != 9 && rounds != 128) pairs = rounds;
      printf("%s  {\"shape\":\"%s\",\"T\":%d,\"pairs\":%d,\"variants\":{",
             first ? "" : ",\n", shapes[s].name, T, pairs);
      first = 0;
      int fv = 1;
      for (size_t v = 0; v < NV; v++) {
        if (VARIANTS[v].q4only && shapes[s].type != 4) {
          if (T == 128) speed_med[s][v] = 1.0;
          continue;
        }
        double *ratios = malloc(sizeof(double) * pairs);
        double *tbs = malloc(sizeof(double) * pairs);
        for (int w = 0; w < 3; w++) {
          run_var(0, m, qs, ad, T, o1); run_var(v, m, qs, ad, T, o2);
        }
        for (int r = 0; r < pairs; r++) {
          double t0, t1, t2, tb, tv;
          if (r % 2 == 0) {
            t0 = now_s(); run_var(0, m, qs, ad, T, o1); t1 = now_s();
            run_var(v, m, qs, ad, T, o2); t2 = now_s();
            tb = t1 - t0; tv = t2 - t1;
          } else {
            t0 = now_s(); run_var(v, m, qs, ad, T, o2); t1 = now_s();
            run_var(0, m, qs, ad, T, o1); t2 = now_s();
            tv = t1 - t0; tb = t2 - t1;
          }
          ratios[r] = tb / tv; tbs[r] = tb;
        }
        double med = median(ratios, pairs);
        double p25 = ratios[pairs / 4], p75 = ratios[(3 * pairs) / 4];
        double tbmed = median(tbs, pairs) * 1e6;
        if (T == 128) {
          if (v == 0) base_med[s] = tbmed;
          speed_med[s][v] = med;
        }
        printf("%s\"%s\":{\"speed_med\":%.4f,\"speed_p25\":%.4f,"
               "\"speed_p75\":%.4f,\"base_us_med\":%.2f}",
               fv ? "" : ",", VARIANTS[v].name, med, p25, p75, tbmed);
        fv = 0;
        fflush(stdout);
        free(ratios); free(tbs);
      }
      printf("}}");
      free(qs); free(ad); free(o1); free(o2); mat_free(m);
    }
  }
  /* aggregate pp128 layer-weighted: gate shape gate+up (2), q shape
   * q+k/2+o (2.5), down shape down+v/3 (1.333); x28 cancels. */
  double w[3] = {2.0, 2.5, 1.0 + 1.0 / 3};
  double tot = 0;
  for (int s = 0; s < NS; s++) tot += w[s] * base_med[s];
  printf("\n ],\n \"aggregate_pp128_layer_us_base\": %.2f,\n"
         " \"aggregate_speed\": {", tot);
  for (size_t v = 0; v < NV; v++) {
    double tv = 0;
    for (int s = 0; s < NS; s++) tv += w[s] * base_med[s] / speed_med[s][v];
    printf("%s\"%s\":%.4f", v ? "," : "", VARIANTS[v].name, tot / tv);
  }
  printf("},\n \"exact_bad\": %d\n}\n", bad);
  return bad ? 2 : 0;
}
