/* s698 micro: decode TU g4 row-group interleave vs CURRENT
 * shipped form. Standalone reimplementation of engine-v20-residue
 * vnni_decode.c matvec512_q8k inner form (s674 Q8K-direct:
 * register-broadcast acts, Q8K bsums; UNPROVED foreign-C surface).
 * s676 priced g4 on the pre-s674 ab-load form; this re-prices it.
 * No engine change. Bitwise-exact gate vs base + scalar oracle. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

typedef struct {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
  uint8_t pad[292 - 4 - 256 - 32];
} Q8k;
_Static_assert(sizeof(Q8k) == 292, "Q8K stride");

typedef struct {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn;
  float *d, *dmin;
} Mat;

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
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
static Q8k *acts_new(int blocks) {
  Q8k *a = xalloc((size_t)blocks * sizeof(Q8k));
  for (int b = 0; b < blocks; b++) {
    a[b].d = 0.01f + b * 0.001f;
    for (int i = 0; i < 256; i++) a[b].qs[i] = (int8_t)(rnd() % 255 - 127);
    for (int j = 0; j < 16; j++) {
      int s = 0;
      for (int k = 0; k < 16; k++) s += a[b].qs[j * 16 + k];
      a[b].bsums[j] = (int16_t)s;
    }
  }
  return a;
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"), noinline))

/* epilogue term, association exactly as shipped TU (s416) */
#define TERM(m, gb, b, S, M, acts)                                     \
  ((m)->type == 4                                                      \
     ? _mm512_mul_ps(_mm512_set1_ps((acts)[b].d),                      \
           _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps((m)->d + (gb) * 16), \
                                       _mm512_cvtepi32_ps(S)),         \
                         _mm512_mul_ps(_mm512_loadu_ps((m)->dmin + (gb) * 16), \
                                       _mm512_cvtepi32_ps(M))))        \
     : _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps((acts)[b].d),        \
                                   _mm512_loadu_ps((m)->d + (gb) * 16)), \
                     _mm512_cvtepi32_ps(S)))

#define SCALE(m, gb, J, j)                                             \
  ((m)->type == 4                                                      \
     ? _mm512_cvtepu8_epi32(_mm_loadu_si128(                           \
           (const __m128i *)((m)->sc + ((gb) * (J) + (j)) * 16)))      \
     : _mm512_cvtepi8_epi32(_mm_loadu_si128(                           \
           (const __m128i *)((m)->sc + ((gb) * (J) + (j)) * 16))))

/* G row-groups interleaved; G=1 is shipped base form verbatim.
 * Broadcast act register shared across groups; per-group
 * arithmetic/order identical to base. Full groups use
 * compile-time G loops (register acc/S/M); tail groups
 * (rows/16 % G) run the G=1 body. */
#define GEN_BODY(G, GSTART)                                            \
  {                                                                    \
    __m512 outv[G];                                                    \
    for (int p = 0; p < G; p++) outv[p] = _mm512_setzero_ps();         \
    for (int b = 0; b < m->blocks; b++) {                              \
      __m512i S[G], M[G];                                              \
      size_t gb[G];                                                    \
      for (int p = 0; p < G; p++) {                                    \
        S[p] = _mm512_setzero_si512(); M[p] = _mm512_setzero_si512();  \
        gb[p] = (size_t)((GSTART) + p) * m->blocks + b;                \
      }                                                                \
      for (int j = 0; j < J; j++) {                                    \
        __m512i acc[G];                                                \
        for (int p = 0; p < G; p++) acc[p] = _mm512_setzero_si512();   \
        for (int chunk = 0; chunk < C; chunk++) {                      \
          int gc = j * C + chunk;                                      \
          int32_t ab4;                                                 \
          memcpy(&ab4, acts[b].qs + gc * 4, 4);                        \
          __m512i abv = _mm512_set1_epi32(ab4);                        \
          for (int p = 0; p < G; p++)                                  \
            acc[p] = _mm512_dpbusd_epi32(                              \
                acc[p],                                                \
                _mm512_loadu_si512(m->w + (gb[p] * 64 + gc) * 64),     \
                abv);                                                  \
        }                                                              \
        for (int p = 0; p < G; p++) {                                  \
          __m512i scale = SCALE(m, gb[p], J, j);                       \
          if (m->type == 4) {                                          \
            int bsum4 = (int)acts[b].bsums[2 * j] +                    \
                        (int)acts[b].bsums[2 * j + 1];                 \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(       \
                (const __m128i *)(m->mn + (gb[p] * 8 + j) * 16)));     \
            S[p] = _mm512_add_epi32(S[p],                              \
                _mm512_mullo_epi32(scale, acc[p]));                    \
            M[p] = _mm512_add_epi32(M[p], _mm512_mullo_epi32(          \
                minv, _mm512_set1_epi32(bsum4)));                      \
          } else {                                                     \
            S[p] = _mm512_add_epi32(S[p], _mm512_mullo_epi32(scale,    \
                _mm512_sub_epi32(acc[p],                               \
                    _mm512_set1_epi32(32 * (int)acts[b].bsums[j]))));  \
          }                                                            \
        }                                                              \
      }                                                                \
      for (int p = 0; p < G; p++)                                      \
        outv[p] = _mm512_add_ps(outv[p],                               \
                                TERM(m, gb[p], b, S[p], M[p], acts));  \
    }                                                                  \
    for (int p = 0; p < G; p++)                                        \
      _mm512_storeu_ps(out + ((GSTART) + p) * 16, outv[p]);            \
  }
#define GEN_G(NAME, G)                                                 \
  TGT static void NAME(Mat *m, const Q8k *acts, float *out) {          \
    const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;     \
    int ng = m->rows / 16, g = 0;                                      \
    for (; g + G <= ng; g += G) GEN_BODY(G, g)                         \
    for (; g < ng; g++) GEN_BODY(1, g)                                 \
  }
GEN_G(k_base, 1)
GEN_G(k_g2, 2)
GEN_G(k_g4, 4)
GEN_G(k_g8, 8)

/* scalar oracle (small shape), same epilogue association */
static void oracle(Mat *m, const Q8k *acts, float *out) {
  int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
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
                   (int)acts[b].qs[gc * 4 + k];
        }
        if (m->type == 4) {
          int bs = (int)acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1];
          S += (int)m->sc[(gb * J + j) * 16 + lane] * acc;
          M += (int)m->mn[(gb * 8 + j) * 16 + lane] * bs;
        } else {
          S += (int)(int8_t)m->sc[(gb * J + j) * 16 + lane] *
               (acc - 32 * (int)acts[b].bsums[j]);
        }
      }
      float term = m->type == 4
          ? acts[b].d * (m->d[gb * 16 + lane] * (float)S -
                     m->dmin[gb * 16 + lane] * (float)M)
          : (acts[b].d * m->d[gb * 16 + lane]) * (float)S;
      outv += term;
    }
    out[r] = outv;
  }
}

typedef void (*Kernel)(Mat *, const Q8k *, float *);
static const struct { const char *name; Kernel fn; } VARIANTS[] = {
  {"base", k_base}, {"g2", k_g2}, {"g4", k_g4}, {"g8", k_g8},
};
#define NV (sizeof(VARIANTS) / sizeof(VARIANTS[0]))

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
  int rounds = argc > 1 ? atoi(argv[1]) : 201;
  int bad = 0;
  /* oracle + tail shapes (rows not multiple of 64: 48, 80) */
  for (int type = 4; type <= 6; type += 2) {
    for (int rows = 32; rows <= 80; rows += 16) {
      Mat *m = mat_new(type, rows, 512);
      Q8k *acts = acts_new(2);
      float *o1 = xalloc((size_t)rows * 4), *o2 = xalloc((size_t)rows * 4);
      oracle(m, acts, o1);
      for (size_t v = 0; v < NV; v++) {
        memset(o2, 0xa5, (size_t)rows * 4);
        VARIANTS[v].fn(m, acts, o2);
        int b = memcmp(o1, o2, (size_t)rows * 4) != 0;
        if (b) printf("EXACT-FAIL oracle Q%d rows%d %s\n", type, rows,
                      VARIANTS[v].name);
        bad += b;
      }
      printf("oracle Q%d rows%d bad=%d\n", type, rows, bad);
      free(acts); free(o1); free(o2); mat_free(m);
    }
  }
  struct Shape { const char *name; int type, rows, cols; } shapes[] = {
    {"q4_q_2048x1024", 4, 2048, 1024},
    {"q4_gate_3072x1024", 4, 3072, 1024},
    {"q6_down_1024x3072", 6, 1024, 3072},
    {"q6_headshard_16384x1024", 6, 16384, 1024},
  };
  int NS = sizeof(shapes) / sizeof(shapes[0]);
  double base_med[8], speed_med[8][16];
  printf("{\n \"shapes\": [\n");
  for (int s = 0; s < NS; s++) {
    Mat *m = mat_new(shapes[s].type, shapes[s].rows, shapes[s].cols);
    Q8k *acts = acts_new(m->blocks);
    float *o1 = xalloc((size_t)shapes[s].rows * 4);
    float *o2 = xalloc((size_t)shapes[s].rows * 4);
    k_base(m, acts, o1);
    for (size_t v = 0; v < NV; v++) {
      memset(o2, 0xa5, (size_t)shapes[s].rows * 4);
      VARIANTS[v].fn(m, acts, o2);
      int b = memcmp(o1, o2, (size_t)shapes[s].rows * 4) != 0;
      if (b) printf("EXACT-FAIL %s %s\n", shapes[s].name, VARIANTS[v].name);
      bad += b;
    }
    int pairs = shapes[s].rows > 8192 ? rounds / 2 : rounds;
    /* round-robin variants per rep (rotated order) so steal
     * epochs are shared across variants, not block-sequential */
    double *ratios[NV], *tbs[NV];
    for (size_t v = 0; v < NV; v++) {
      ratios[v] = malloc(sizeof(double) * pairs);
      tbs[v] = malloc(sizeof(double) * pairs);
      for (int w = 0; w < 5; w++) {
        k_base(m, acts, o1); VARIANTS[v].fn(m, acts, o2);
      }
    }
    for (int r = 0; r < pairs; r++) {
      for (size_t k = 0; k < NV; k++) {
        size_t v = (k + r) % NV;
        double t0, t1, t2, tb, tv;
        if ((r + k) % 2 == 0) {
          t0 = now_s(); k_base(m, acts, o1); t1 = now_s();
          VARIANTS[v].fn(m, acts, o2); t2 = now_s();
          tb = t1 - t0; tv = t2 - t1;
        } else {
          t0 = now_s(); VARIANTS[v].fn(m, acts, o2); t1 = now_s();
          k_base(m, acts, o1); t2 = now_s();
          tv = t1 - t0; tb = t2 - t1;
        }
        ratios[v][r] = tb / tv; tbs[v][r] = tb;
      }
    }
    printf("  {\"shape\":\"%s\",\"pairs\":%d,\"variants\":{",
           shapes[s].name, pairs);
    for (size_t v = 0; v < NV; v++) {
      double med = median(ratios[v], pairs);
      double p25 = ratios[v][pairs / 4], p75 = ratios[v][(3 * pairs) / 4];
      double tbmed = median(tbs[v], pairs) * 1e6;
      if (v == 0) base_med[s] = tbmed;
      speed_med[s][v] = med;
      printf("%s\"%s\":{\"speed_med\":%.4f,\"speed_p25\":%.4f,"
             "\"speed_p75\":%.4f,\"base_us_med\":%.2f}",
             v ? "," : "", VARIANTS[v].name, med, p25, p75, tbmed);
      fflush(stdout);
      free(ratios[v]); free(tbs[v]);
    }
    printf("}}%s\n", s + 1 < NS ? "," : "");
    free(acts); free(o1); free(o2); mat_free(m);
  }
  double w[4] = {28 + 14 + 28, 56, 28 + 28.0 / 3, 151936.0 / 16384};
  double tot = 0;
  for (int s = 0; s < NS; s++) tot += w[s] * base_med[s];
  printf(" ],\n \"aggregate_token_us_base\": %.2f,\n \"aggregate_speed\": {",
         tot);
  for (size_t v = 0; v < NV; v++) {
    double tv = 0;
    for (int s = 0; s < NS; s++)
      tv += w[s] * base_med[s] / speed_med[s][v];
    printf("%s\"%s\":%.4f", v ? "," : "", VARIANTS[v].name, tot / tv);
  }
  printf("},\n \"aggregate_speed_excl_head\": {");
  double tot3 = 0;
  for (int s = 0; s < 3; s++) tot3 += w[s] * base_med[s];
  for (size_t v = 0; v < NV; v++) {
    double tv = 0;
    for (int s = 0; s < 3; s++) tv += w[s] * base_med[s] / speed_med[s][v];
    printf("%s\"%s\":%.4f", v ? "," : "", VARIANTS[v].name, tot3 / tv);
  }
  printf("},\n \"exact_bad\": %d\n}\n", bad);
  return bad ? 2 : 0;
}
