// s476 decode norm fuse residual exact probe (foreign-C model).
// Mirrors engine-v19-kvauto decode chain per norm site (h=1024):
//   cur:            scalar x+=proj; scalar ss; scalar y=x*w*inv
//                   per 256-block; quantize_block (guard/amax/scan/qs/bsums)
//   fuse:           x[i]=x[i]+proj[i] and ss+=xn*xn in one scalar pass
//   fuse+recompute: fuse, hn not materialized; quantize recomputes y
//   noresid:        norm_quant only (ceiling, NOT exact)
// Compile -ffp-contract=off: no FMA, per-element ops identical.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define H 1024
#define NB (H / 256)
#define EPS 1e-6f

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;

// quantize_block replica (engine.rt:1182). src: materialized y,
// or NULL with (x,w,inv) to recompute y=x*w*inv per element.
static inline float elem(const float *y, const float *x, const float *w,
                         float inv, int j) {
  return y ? y[j] : x[j] * w[j] * inv;
}
static void quantize_block(const float *y, const float *x, const float *w,
                           float inv, Q8K *out) {
  for (int j = 0; j < 256; j++) {           // finite guard, scalar
    float v = elem(y, x, w, inv, j);
    if (v * 0.0f != 0.0f) { fprintf(stderr, "guard\n"); exit(2); }
  }
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  for (int j = 0; j < 256; j += 32) {
    float buf[32];
    const float *s;
    if (y) s = y + j;
    else { for (int k = 0; k < 32; k++) buf[k] = x[j+k] * w[j+k] * inv; s = buf; }
    a0 = _mm256_max_ps(a0, _mm256_and_ps(_mm256_loadu_ps(s),      absmask));
    a1 = _mm256_max_ps(a1, _mm256_and_ps(_mm256_loadu_ps(s + 8),  absmask));
    a2 = _mm256_max_ps(a2, _mm256_and_ps(_mm256_loadu_ps(s + 16), absmask));
    a3 = _mm256_max_ps(a3, _mm256_and_ps(_mm256_loadu_ps(s + 24), absmask));
  }
  __m256 av = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
  float ava[8]; _mm256_storeu_ps(ava, av);
  float amax = 0.0f;
  for (int k = 0; k < 8; k++) if (ava[k] > amax) amax = ava[k];
  if (amax == 0.0f) {
    out->d = 0.0f; memset(out->qs, 0, 256); memset(out->bsums, 0, 32);
    return;
  }
  if (amax < 3.7615819e-37f) { fprintf(stderr, "guard tiny\n"); exit(2); }
  float max = 0.0f;
  for (int j = 0; j < 256; j += 8) {
    float buf[8]; const float *s;
    if (y) s = y + j;
    else { for (int k = 0; k < 8; k++) buf[k] = x[j+k] * w[j+k] * inv; s = buf; }
    __m256 eq = _mm256_cmp_ps(
        _mm256_and_ps(_mm256_loadu_ps(s), absmask),
        _mm256_set1_ps(amax), _CMP_EQ_OQ);
    int bits = _mm256_movemask_ps(eq);
    if (bits) { max = s[__builtin_ctz((unsigned)bits)]; break; }
  }
  float iscale = -127.0f / max;
  __m256 iv = _mm256_set1_ps(iscale);
  __m256 magic = _mm256_set1_ps(12582912.0f);
  for (int j = 0; j < 256; j += 32) {
    for (int c = 0; c < 4; c++) {
      int at = j + c * 8;
      float buf[8]; const float *s;
      if (y) s = y + at;
      else { for (int k = 0; k < 8; k++) buf[k] = x[at+k] * w[at+k] * inv; s = buf; }
      float a[8];
      _mm256_storeu_ps(a, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(s), iv), magic));
      for (int k = 0; k < 8; k++) {          // per-lane cast, as engine
        int v = (int)a[k] - 12582912;
        if (v > 127) v = 127;
        out->qs[at + k] = (int8_t)v;
      }
    }
  }
  for (int b = 0; b < 16; b++) {
    int sum = 0;
    for (int k = 0; k < 16; k++) sum += out->qs[b * 16 + k];
    out->bsums[b] = (int16_t)sum;
  }
  out->d = 1.0f / iscale;
}

static void y_and_quant(const float *x, const float *w, float inv,
                        float *hn, Q8K *acts, int recompute) {
  for (int b = 0; b < NB; b++) {
    if (!recompute)
      for (int i = 0; i < 256; i++)
        hn[b*256+i] = x[b*256+i] * w[b*256+i] * inv;
    quantize_block(recompute ? NULL : hn + b*256,
                   x + b*256, w + b*256, inv, &acts[b]);
  }
}

__attribute__((noinline))
static void v_cur(float *x, const float *proj, const float *w,
                  float *hn, Q8K *acts) {
  for (int i = 0; i < H; i++) x[i] += proj[i];
  float ss = 0.0f;
  for (int i = 0; i < H; i++) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(ss / (float)H + EPS);
  y_and_quant(x, w, inv, hn, acts, 0);
}
__attribute__((noinline))
static void v_fuse(float *x, const float *proj, const float *w,
                   float *hn, Q8K *acts) {
  float ss = 0.0f;
  for (int i = 0; i < H; i++) {
    float xn = x[i] + proj[i];
    x[i] = xn;
    ss += xn * xn;
  }
  float inv = 1.0f / sqrtf(ss / (float)H + EPS);
  y_and_quant(x, w, inv, hn, acts, 0);
}
__attribute__((noinline))
static void v_fuse_recompute(float *x, const float *proj, const float *w,
                             float *hn, Q8K *acts) {
  (void)hn;
  float ss = 0.0f;
  for (int i = 0; i < H; i++) {
    float xn = x[i] + proj[i];
    x[i] = xn;
    ss += xn * xn;
  }
  float inv = 1.0f / sqrtf(ss / (float)H + EPS);
  y_and_quant(x, w, inv, hn, acts, 1);
}
__attribute__((noinline))
static void v_noresid(float *x, const float *proj, const float *w,
                      float *hn, Q8K *acts) {
  (void)proj;
  float ss = 0.0f;
  for (int i = 0; i < H; i++) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(ss / (float)H + EPS);
  y_and_quant(x, w, inv, hn, acts, 0);
}

typedef void (*Variant)(float *, const float *, const float *, float *, Q8K *);
static const char *names[] = {"cur", "curAA", "fuse", "fuse_recompute", "noresid"};
static Variant vars[] = {v_cur, v_cur, v_fuse, v_fuse_recompute, v_noresid};
#define NV 5

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static float frand(float scale) {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return ((float)(rng >> 40) / 16777216.0f - 0.5f) * 2.0f * scale;
}

static int exact_case(const char *label, const float *x0, const float *proj,
                      const float *w) {
  static float xa[H], xb[H], xc[H], ha[H], hb[H];
  static Q8K aa[NB], ab[NB], ac[NB];
  memcpy(xa, x0, sizeof xa); memcpy(xb, x0, sizeof xb); memcpy(xc, x0, sizeof xc);
  memset(ha, 0x5a, sizeof ha); memset(hb, 0x5a, sizeof hb);
  v_cur(xa, proj, w, ha, aa);
  v_fuse(xb, proj, w, hb, ab);
  v_fuse_recompute(xc, proj, w, hb, ac);
  int ok = !memcmp(xa, xb, sizeof xa) && !memcmp(xa, xc, sizeof xa) &&
           !memcmp(ha, hb, sizeof ha) &&
           !memcmp(aa, ab, sizeof aa) && !memcmp(aa, ac, sizeof aa);
  printf("exact %-28s %s\n", label, ok ? "PASS" : "FAIL");
  if (!ok) {
    for (int i = 0; i < H; i++)
      if (memcmp(&xa[i], &xb[i], 4) || memcmp(&ha[i], &hb[i], 4))
        { printf("  first x/hn diff i=%d\n", i); break; }
    for (int b = 0; b < NB; b++)
      if (memcmp(&aa[b], &ab[b], sizeof(Q8K)) || memcmp(&aa[b], &ac[b], sizeof(Q8K)))
        { printf("  acts diff block=%d d %g %g %g\n", b, aa[b].d, ab[b].d, ac[b].d); break; }
  }
  return ok;
}

static int run_exact(void) {
  static float x[H], proj[H], w[H];
  int pass = 0, total = 0;
  for (int t = 0; t < 8; t++) {
    float sc = (float[]){1.0f, 0.01f, 30.0f, 1e-4f, 300.0f, 1e-6f, 3.0f, 0.3f}[t];
    for (int i = 0; i < H; i++) { x[i] = frand(sc); proj[i] = frand(sc * 0.3f); w[i] = 1.0f + frand(0.5f); }
    char lab[32]; snprintf(lab, sizeof lab, "random scale=%g", sc);
    total++; pass += exact_case(lab, x, proj, w);
  }
  // adversarial
  for (int i = 0; i < H; i++) { x[i] = 0.0f; proj[i] = 0.0f; w[i] = 1.0f; }
  total++; pass += exact_case("all zero (amax=0)", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = frand(2); proj[i] = -x[i]; w[i] = 1.0f + frand(0.5f); }
  total++; pass += exact_case("proj==-x cancellation", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = (i & 1) ? -0.0f : 0.0f; proj[i] = (i & 2) ? -0.0f : 0.0f; w[i] = (i & 1) ? -1.0f : 1.0f; }
  x[7] = 1.5f; proj[7] = 0.25f;
  total++; pass += exact_case("+-0 mix + spike", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = 0.001f; proj[i] = 0.0f; w[i] = 1.0f; }
  x[100] = 5.0f; x[700] = -5.0f;   // amax tie, + first wins
  total++; pass += exact_case("amax tie +5 before -5", x, proj, w);
  x[100] = -5.0f; x[700] = 5.0f;   // amax tie, - first wins
  total++; pass += exact_case("amax tie -5 before +5", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = 1e-30f; proj[i] = 1e-31f; w[i] = 1e-8f; }
  x[3] = 1e-20f;
  total++; pass += exact_case("tiny/subnormal y", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = frand(1e17f); proj[i] = frand(1e16f); w[i] = 1.0f; }
  total++; pass += exact_case("huge finite ss", x, proj, w);
  for (int i = 0; i < H; i++) { x[i] = 0.0f; proj[i] = 0.0f; w[i] = -2.0f; }
  proj[1023] = -4.0f;
  total++; pass += exact_case("single spike last, w<0", x, proj, w);
  printf("exact total %d/%d\n", pass, total);
  return pass == total;
}

#define NSET 56
static float xs[NSET][H], projs[NSET][H], ws[NSET][H], hn[H];
static Q8K acts[NB];
static volatile float sink;

static double cpu_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
  double d = *(const double *)a - *(const double *)b;
  return (d > 0) - (d < 0);
}

int main(void) {
  if (!run_exact()) return 1;
  for (int s = 0; s < NSET; s++)
    for (int i = 0; i < H; i++) {
      xs[s][i] = frand(1.0f);
      projs[s][i] = frand(0.01f);   // slow drift across reuses
      ws[s][i] = 1.0f + frand(0.5f);
    }
  const int ROUNDS = 25, ITERS = 2000;
  static double t[NV][25];
  for (int r = 0; r < ROUNDS; r++) {
    for (int k = 0; k < NV; k++) {
      int v = (k + r) % NV;                     // rotate order
      double t0 = cpu_now();
      for (int it = 0; it < ITERS; it++) {
        int s = it % NSET;
        vars[v](xs[s], projs[s], ws[s], hn, acts);
      }
      t[v][r] = (cpu_now() - t0) / ITERS * 1e6; // us/norm
      sink += hn[0] + acts[0].d + xs[0][0];
    }
  }
  printf("sink=%g\n", sink);
  for (int v = 0; v < NV; v++) {
    double sorted[25]; memcpy(sorted, t[v], sizeof sorted);
    qsort(sorted, ROUNDS, sizeof(double), cmp_d);
    printf("%-15s median %.3f us/norm  min %.3f max %.3f\n",
           names[v], sorted[ROUNDS/2], sorted[0], sorted[ROUNDS-1]);
  }
  for (int v = 1; v < NV; v++) {
    double ratio[25];
    for (int r = 0; r < ROUNDS; r++) ratio[r] = t[0][r] / t[v][r];
    qsort(ratio, ROUNDS, sizeof(double), cmp_d);
    printf("paired cur/%-15s median %.4f  range [%.4f, %.4f]\n",
           names[v], ratio[ROUNDS/2], ratio[0], ratio[ROUNDS-1]);
  }
  double d_fuse[25], d_rec[25];
  for (int r = 0; r < ROUNDS; r++) {
    d_fuse[r] = t[0][r] - t[2][r];
    d_rec[r] = t[2][r] - t[3][r];
  }
  qsort(d_fuse, ROUNDS, sizeof(double), cmp_d);
  qsort(d_rec, ROUNDS, sizeof(double), cmp_d);
  printf("paired saving fuse vs cur median %.3f us/norm -> x56 %.1f us/step, %.3f%% of 32.7ms decode\n",
         d_fuse[ROUNDS/2], d_fuse[ROUNDS/2] * 56,
         d_fuse[ROUNDS/2] * 56 / 32700.0 * 100.0);
  printf("paired saving recompute vs fuse median %.3f us/norm\n", d_rec[ROUNDS/2]);
  return 0;
}
