/* s676 micro: multi-accumulator TU matvec vs current TU form.
 * Standalone reimplementation of engine-v20-vnni vnni_decode.c
 * matvec512 inner form (UNPROVED foreign-C surface). No engine
 * change. Bitwise-exact gate vs base + scalar oracle. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

typedef struct {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn;
  float *d, *dmin;
  uint8_t *ab;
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
  m->ab = xalloc((size_t)m->blocks * 64 * 64);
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
  free(m->dmin); free(m->ab); free(m);
}

/* prep identical to shipped TU: bsum recompute + ab broadcast */
static void prep(Mat *m, const int8_t *qs, int bsum4[64][8],
                 int bsum6[64][16]) {
  for (int b = 0; b < m->blocks; b++) {
    for (int j = 0; j < 16; j++) {
      int s = 0;
      for (int k = 0; k < 16; k++) s += qs[b * 256 + j * 16 + k];
      bsum6[b][j] = s;
    }
    for (int j = 0; j < 8; j++)
      bsum4[b][j] = bsum6[b][2 * j] + bsum6[b][2 * j + 1];
    for (int gc = 0; gc < 64; gc++)
      for (int lane = 0; lane < 16; lane++)
        memcpy(m->ab + ((size_t)b * 64 + gc) * 64 + lane * 4,
               qs + b * 256 + gc * 4, 4);
  }
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"), noinline))

/* epilogue term, association exactly as shipped TU */
#define TERM(m, gb, b, S, M, ad)                                       \
  ((m)->type == 4                                                      \
     ? _mm512_mul_ps(_mm512_set1_ps((ad)[b]),                          \
           _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps((m)->d + (gb) * 16), \
                                       _mm512_cvtepi32_ps(S)),         \
                         _mm512_mul_ps(_mm512_loadu_ps((m)->dmin + (gb) * 16), \
                                       _mm512_cvtepi32_ps(M))))        \
     : _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps((ad)[b]),            \
                                   _mm512_loadu_ps((m)->d + (gb) * 16)), \
                     _mm512_cvtepi32_ps(S)))

#define SCALE(m, gb, J, j)                                             \
  ((m)->type == 4                                                      \
     ? _mm512_cvtepu8_epi32(_mm_loadu_si128(                           \
           (const __m128i *)((m)->sc + ((gb) * (J) + (j)) * 16)))      \
     : _mm512_cvtepi8_epi32(_mm_loadu_si128(                           \
           (const __m128i *)((m)->sc + ((gb) * (J) + (j)) * 16))))

/* MODE 0 base, 1 acc2, 2 acc4 */
#define GEN_ACC(NAME, NACC)                                            \
  TGT static void NAME(Mat *m, const int8_t *qs, const float *ad,      \
                       float *out) {                                   \
    const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;     \
    int bsum4[64][8], bsum6[64][16];                                  \
    prep(m, qs, bsum4, bsum6);                                        \
    for (int g = 0; g < m->rows / 16; g++) {                           \
      __m512 outv = _mm512_setzero_ps();                               \
      for (int b = 0; b < m->blocks; b++) {                            \
        size_t gb = (size_t)g * m->blocks + b;                         \
        __m512i S = _mm512_setzero_si512(), M = _mm512_setzero_si512(); \
        for (int j = 0; j < J; j++) {                                  \
          __m512i acc[NACC];                                           \
          for (int a = 0; a < NACC; a++) acc[a] = _mm512_setzero_si512(); \
          for (int chunk = 0; chunk < C; chunk++) {                    \
            int gc = j * C + chunk;                                    \
            acc[chunk % NACC] = _mm512_dpbusd_epi32(                   \
                acc[chunk % NACC],                                     \
                _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64),        \
                _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64)); \
          }                                                            \
          __m512i accall = acc[0];                                     \
          for (int a = 1; a < NACC; a++)                               \
            accall = _mm512_add_epi32(accall, acc[a]);                 \
          __m512i scale = SCALE(m, gb, J, j);                          \
          if (m->type == 4) {                                          \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(       \
                (const __m128i *)(m->mn + (gb * 8 + j) * 16)));        \
            S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, accall)); \
            M = _mm512_add_epi32(M, _mm512_mullo_epi32(                \
                minv, _mm512_set1_epi32(bsum4[b][j])));                \
          } else {                                                     \
            S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale,          \
                _mm512_sub_epi32(accall,                               \
                    _mm512_set1_epi32(32 * bsum6[b][j]))));            \
          }                                                            \
        }                                                              \
        outv = _mm512_add_ps(outv, TERM(m, gb, b, S, M, ad));          \
      }                                                                \
      _mm512_storeu_ps(out + g * 16, outv);                            \
    }                                                                  \
  }
GEN_ACC(k_base, 1)
GEN_ACC(k_acc2, 2)
GEN_ACC(k_acc4, 4)

/* MODE jpar: P j-groups interleaved, partial S/M */
#define GEN_JPAR(NAME, P)                                              \
  TGT static void NAME(Mat *m, const int8_t *qs, const float *ad,      \
                       float *out) {                                   \
    const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;     \
    int bsum4[64][8], bsum6[64][16];                                  \
    prep(m, qs, bsum4, bsum6);                                        \
    for (int g = 0; g < m->rows / 16; g++) {                           \
      __m512 outv = _mm512_setzero_ps();                               \
      for (int b = 0; b < m->blocks; b++) {                            \
        size_t gb = (size_t)g * m->blocks + b;                         \
        __m512i Sp[P], Mp[P];                                          \
        for (int p = 0; p < P; p++) {                                  \
          Sp[p] = _mm512_setzero_si512();                              \
          Mp[p] = _mm512_setzero_si512();                              \
        }                                                              \
        for (int jj = 0; jj < J; jj += P) {                            \
          __m512i acc[P];                                              \
          for (int p = 0; p < P; p++) acc[p] = _mm512_setzero_si512(); \
          for (int chunk = 0; chunk < C; chunk++)                      \
            for (int p = 0; p < P; p++) {                              \
              int gc = (jj + p) * C + chunk;                           \
              acc[p] = _mm512_dpbusd_epi32(                            \
                  acc[p], _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64), \
                  _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64)); \
            }                                                          \
          for (int p = 0; p < P; p++) {                                \
            int j = jj + p;                                            \
            __m512i scale = SCALE(m, gb, J, j);                        \
            if (m->type == 4) {                                        \
              __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(     \
                  (const __m128i *)(m->mn + (gb * 8 + j) * 16)));      \
              Sp[p] = _mm512_add_epi32(Sp[p],                          \
                  _mm512_mullo_epi32(scale, acc[p]));                  \
              Mp[p] = _mm512_add_epi32(Mp[p], _mm512_mullo_epi32(      \
                  minv, _mm512_set1_epi32(bsum4[b][j])));              \
            } else {                                                   \
              Sp[p] = _mm512_add_epi32(Sp[p], _mm512_mullo_epi32(scale, \
                  _mm512_sub_epi32(acc[p],                             \
                      _mm512_set1_epi32(32 * bsum6[b][j]))));          \
            }                                                          \
          }                                                            \
        }                                                              \
        __m512i S = Sp[0], M = Mp[0];                                  \
        for (int p = 1; p < P; p++) {                                  \
          S = _mm512_add_epi32(S, Sp[p]);                              \
          M = _mm512_add_epi32(M, Mp[p]);                              \
        }                                                              \
        outv = _mm512_add_ps(outv, TERM(m, gb, b, S, M, ad));          \
      }                                                                \
      _mm512_storeu_ps(out + g * 16, outv);                            \
    }                                                                  \
  }
GEN_JPAR(k_jpar2, 2)
GEN_JPAR(k_jpar4, 4)

/* g2: two row groups interleaved, base inner form */
TGT static void k_g2(Mat *m, const int8_t *qs, const float *ad,
                     float *out) {
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  int bsum4[64][8], bsum6[64][16];
  prep(m, qs, bsum4, bsum6);
  for (int g = 0; g + 1 < m->rows / 16; g += 2) {
    __m512 outv[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int b = 0; b < m->blocks; b++) {
      __m512i S[2], M[2];
      for (int p = 0; p < 2; p++) {
        S[p] = _mm512_setzero_si512(); M[p] = _mm512_setzero_si512();
      }
      size_t gb[2] = {(size_t)g * m->blocks + b,
                      (size_t)(g + 1) * m->blocks + b};
      for (int j = 0; j < J; j++) {
        __m512i acc[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          __m512i abv =
              _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64);
          for (int p = 0; p < 2; p++)
            acc[p] = _mm512_dpbusd_epi32(
                acc[p], _mm512_loadu_si512(m->w + (gb[p] * 64 + gc) * 64),
                abv);
        }
        for (int p = 0; p < 2; p++) {
          __m512i scale = SCALE(m, gb[p], J, j);
          if (m->type == 4) {
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                (const __m128i *)(m->mn + (gb[p] * 8 + j) * 16)));
            S[p] = _mm512_add_epi32(S[p],
                _mm512_mullo_epi32(scale, acc[p]));
            M[p] = _mm512_add_epi32(M[p], _mm512_mullo_epi32(
                minv, _mm512_set1_epi32(bsum4[b][j])));
          } else {
            S[p] = _mm512_add_epi32(S[p], _mm512_mullo_epi32(scale,
                _mm512_sub_epi32(acc[p],
                    _mm512_set1_epi32(32 * bsum6[b][j]))));
          }
        }
      }
      for (int p = 0; p < 2; p++)
        outv[p] = _mm512_add_ps(outv[p], TERM(m, gb[p], b, S[p], M[p], ad));
    }
    _mm512_storeu_ps(out + g * 16, outv[0]);
    _mm512_storeu_ps(out + (g + 1) * 16, outv[1]);
  }
}


/* g4: four row groups interleaved (exploratory, added after g2
 * session2/3 signal; not in pre-registered hypotheses) */
#define GEN_G(NAME, G)                                                 \
  TGT static void NAME(Mat *m, const int8_t *qs, const float *ad,      \
                       float *out) {                                   \
    const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;     \
    int bsum4[64][8], bsum6[64][16];                                  \
    prep(m, qs, bsum4, bsum6);                                        \
    for (int g = 0; g + G - 1 < m->rows / 16; g += G) {                \
      __m512 outv[G];                                                  \
      for (int p = 0; p < G; p++) outv[p] = _mm512_setzero_ps();       \
      for (int b = 0; b < m->blocks; b++) {                            \
        __m512i S[G], M[G];                                            \
        size_t gb[G];                                                  \
        for (int p = 0; p < G; p++) {                                  \
          S[p] = _mm512_setzero_si512(); M[p] = _mm512_setzero_si512(); \
          gb[p] = (size_t)(g + p) * m->blocks + b;                     \
        }                                                              \
        for (int j = 0; j < J; j++) {                                  \
          __m512i acc[G];                                              \
          for (int p = 0; p < G; p++) acc[p] = _mm512_setzero_si512(); \
          for (int chunk = 0; chunk < C; chunk++) {                    \
            int gc = j * C + chunk;                                    \
            __m512i abv =                                              \
                _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64); \
            for (int p = 0; p < G; p++)                                \
              acc[p] = _mm512_dpbusd_epi32(                            \
                  acc[p],                                              \
                  _mm512_loadu_si512(m->w + (gb[p] * 64 + gc) * 64),   \
                  abv);                                                \
          }                                                            \
          for (int p = 0; p < G; p++) {                                \
            __m512i scale = SCALE(m, gb[p], J, j);                     \
            if (m->type == 4) {                                        \
              __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(     \
                  (const __m128i *)(m->mn + (gb[p] * 8 + j) * 16)));   \
              S[p] = _mm512_add_epi32(S[p],                            \
                  _mm512_mullo_epi32(scale, acc[p]));                  \
              M[p] = _mm512_add_epi32(M[p], _mm512_mullo_epi32(        \
                  minv, _mm512_set1_epi32(bsum4[b][j])));              \
            } else {                                                   \
              S[p] = _mm512_add_epi32(S[p], _mm512_mullo_epi32(scale,  \
                  _mm512_sub_epi32(acc[p],                             \
                      _mm512_set1_epi32(32 * bsum6[b][j]))));          \
            }                                                          \
          }                                                            \
        }                                                              \
        for (int p = 0; p < G; p++)                                    \
          outv[p] = _mm512_add_ps(outv[p],                             \
                                  TERM(m, gb[p], b, S[p], M[p], ad));  \
      }                                                                \
      for (int p = 0; p < G; p++)                                      \
        _mm512_storeu_ps(out + (g + p) * 16, outv[p]);                 \
    }                                                                  \
  }
GEN_G(k_g4, 4)

/* scalar oracle (small shape), same epilogue association */
static void oracle(Mat *m, const int8_t *qs, const float *ad, float *out) {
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
                   (int)qs[b * 256 + gc * 4 + k];
        }
        if (m->type == 4) {
          int bs = 0;
          for (int k = 0; k < 32; k++) bs += qs[b * 256 + j * 32 + k];
          S += (int)m->sc[(gb * J + j) * 16 + lane] * acc;
          M += (int)m->mn[(gb * 8 + j) * 16 + lane] * bs;
        } else {
          int bs = 0;
          for (int k = 0; k < 16; k++) bs += qs[b * 256 + j * 16 + k];
          S += (int)(int8_t)m->sc[(gb * J + j) * 16 + lane] *
               (acc - 32 * bs);
        }
      }
      float term = m->type == 4
          ? ad[b] * (m->d[gb * 16 + lane] * (float)S -
                     m->dmin[gb * 16 + lane] * (float)M)
          : (ad[b] * m->d[gb * 16 + lane]) * (float)S;
      outv += term;
    }
    out[r] = outv;
  }
}

typedef void (*Kernel)(Mat *, const int8_t *, const float *, float *);
static const struct { const char *name; Kernel fn; } VARIANTS[] = {
  {"base", k_base}, {"acc2", k_acc2}, {"acc4", k_acc4},
  {"jpar2", k_jpar2}, {"jpar4", k_jpar4}, {"g2", k_g2},
  {"g4", k_g4},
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
  int rounds = argc > 1 ? atoi(argv[1]) : 201; /* pairs */
  /* exactness: oracle small + bitwise all shapes */
  int bad = 0;
  for (int type = 4; type <= 6; type += 2) {
    Mat *m = mat_new(type, 32, 512);
    int8_t *qs = xalloc(512);
    float *ad = xalloc(2 * 4), *o1 = xalloc(32 * 4), *o2 = xalloc(32 * 4);
    for (int i = 0; i < 512; i++) qs[i] = (int8_t)(rnd() % 255 - 127);
    ad[0] = 0.021f; ad[1] = 0.017f;
    oracle(m, qs, ad, o1);
    k_base(m, qs, ad, o2);
    int b = memcmp(o1, o2, 32 * 4) != 0;
    printf("oracle Q%d bad=%d\n", type, b);
    bad += b;
    free(qs); free(ad); free(o1); free(o2); mat_free(m);
  }
  struct Shape { const char *name; int type, rows, cols, reps; } shapes[] = {
    {"q4_q_2048x1024", 4, 2048, 1024, 300},
    {"q4_gate_3072x1024", 4, 3072, 1024, 200},
    {"q6_down_1024x3072", 6, 1024, 3072, 200},
    {"q6_headshard_16384x1024", 6, 16384, 1024, 20},
  };
  int NS = sizeof(shapes) / sizeof(shapes[0]);
  double base_med[8], speed_med[8][16];
  printf("{\n \"shapes\": [\n");
  for (int s = 0; s < NS; s++) {
    Mat *m = mat_new(shapes[s].type, shapes[s].rows, shapes[s].cols);
    int8_t *qs = xalloc(shapes[s].cols);
    float *ad = xalloc(m->blocks * 4);
    float *o1 = xalloc((size_t)shapes[s].rows * 4);
    float *o2 = xalloc((size_t)shapes[s].rows * 4);
    for (int i = 0; i < shapes[s].cols; i++)
      qs[i] = (int8_t)(rnd() % 255 - 127);
    for (int i = 0; i < m->blocks; i++) ad[i] = 0.01f + i * 0.001f;
    k_base(m, qs, ad, o1);
    for (size_t v = 0; v < NV; v++) {
      memset(o2, 0xa5, (size_t)shapes[s].rows * 4);
      VARIANTS[v].fn(m, qs, ad, o2);
      int b = memcmp(o1, o2, (size_t)shapes[s].rows * 4) != 0;
      if (b) printf("EXACT-FAIL %s %s\n", shapes[s].name, VARIANTS[v].name);
      bad += b;
    }
    int pairs = shapes[s].rows > 8192 ? rounds / 2 : rounds;
    printf("  {\"shape\":\"%s\",\"pairs\":%d,\"variants\":{",
           shapes[s].name, pairs);
    for (size_t v = 0; v < NV; v++) {
      double *ratios = malloc(sizeof(double) * pairs);
      double *tbs = malloc(sizeof(double) * pairs);
      for (int w = 0; w < 5; w++) {
        k_base(m, qs, ad, o1); VARIANTS[v].fn(m, qs, ad, o2);
      }
      for (int r = 0; r < pairs; r++) {
        double t0, t1, t2, tb, tv;
        if (r % 2 == 0) {
          t0 = now_s(); k_base(m, qs, ad, o1); t1 = now_s();
          VARIANTS[v].fn(m, qs, ad, o2); t2 = now_s();
          tb = t1 - t0; tv = t2 - t1;
        } else {
          t0 = now_s(); VARIANTS[v].fn(m, qs, ad, o2); t1 = now_s();
          k_base(m, qs, ad, o1); t2 = now_s();
          tv = t1 - t0; tb = t2 - t1;
        }
        ratios[r] = tb / tv; tbs[r] = tb;
      }
      double med = median(ratios, pairs);
      double p25 = ratios[pairs / 4], p75 = ratios[(3 * pairs) / 4];
      double tbmed = median(tbs, pairs) * 1e6;
      if (v == 0) base_med[s] = tbmed;
      speed_med[s][v] = med;
      printf("%s\"%s\":{\"speed_med\":%.4f,\"speed_p25\":%.4f,"
             "\"speed_p75\":%.4f,\"base_us_med\":%.2f}",
             v ? "," : "", VARIANTS[v].name, med, p25, p75, tbmed);
      fflush(stdout);
      free(ratios); free(tbs);
    }
    printf("}}%s\n", s + 1 < NS ? "," : "");
    free(qs); free(ad); free(o1); free(o2); mat_free(m);
  }
  /* aggregate decode-token weighted: q shape proxies q28+k28/2+o28;
   * gate shape gate28+up28; down shape down28+v28/3; head shard
   * scaled 151936/32768 x1. Shares from base medians. */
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
