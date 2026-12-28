/* s505 micro: d!=128 f32 kv_write fallback, scalar (novec)
 * vs Simd16 chunk+tail (AVX512 intrinsics) vs memcpy.
 * Token-equivalent = 28 layers x 8 kv heads x K+V copy into
 * cap-strided cache, pos rotating. Exactness (memcmp +
 * sentinels) checked per d before timing. CPU-time paired
 * interleaved rounds, order rotated, A/A control.
 * Build: gcc -O3 -march=x86-64-v3 -mavx512f
 *   -fno-tree-vectorize -fno-tree-slp-vectorize
 * (scalar arm stays scalar; intrinsics/memcpy unaffected). */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 28
#define NKV 8
#define CAP 256
#define DMAX 256
static float ksrc[LAYERS][NKV][DMAX], vsrc[LAYERS][NKV][DMAX];
static float kcache[LAYERS][NKV][CAP][DMAX];
static float vcache[LAYERS][NKV][CAP][DMAX];
static float kref[LAYERS][NKV][CAP][DMAX];
static float vref[LAYERS][NKV][CAP][DMAX];
static int D;

static void arm_scalar(float *kc, float *vc, int pos) {
  for (int li = 0; li < LAYERS; li++)
    for (int j = 0; j < NKV; j++) {
      float *kd = kc + ((li * NKV + j) * CAP + pos) * D;
      float *vd = vc + ((li * NKV + j) * CAP + pos) * D;
      for (int i = 0; i < D; i++) {
        kd[i] = ksrc[li][j][i];
        vd[i] = vsrc[li][j][i];
      }
    }
}
static void arm_simd16(float *kc, float *vc, int pos) {
  for (int li = 0; li < LAYERS; li++)
    for (int j = 0; j < NKV; j++) {
      float *kd = kc + ((li * NKV + j) * CAP + pos) * D;
      float *vd = vc + ((li * NKV + j) * CAP + pos) * D;
      int i = 0;
      for (; i + 16 <= D; i += 16) {
        _mm512_storeu_ps(kd + i, _mm512_loadu_ps(ksrc[li][j] + i));
        _mm512_storeu_ps(vd + i, _mm512_loadu_ps(vsrc[li][j] + i));
      }
      for (; i < D; i++) {
        kd[i] = ksrc[li][j][i];
        vd[i] = vsrc[li][j][i];
      }
    }
}
static void arm_memcpy(float *kc, float *vc, int pos) {
  for (int li = 0; li < LAYERS; li++)
    for (int j = 0; j < NKV; j++) {
      memcpy(kc + ((li * NKV + j) * CAP + pos) * D,
             ksrc[li][j], D * sizeof(float));
      memcpy(vc + ((li * NKV + j) * CAP + pos) * D,
             vsrc[li][j], D * sizeof(float));
    }
}
typedef void (*arm_fn)(float *, float *, int);
static const char *names[] = {"scalar", "scalarAA", "simd16", "memcpy"};
static arm_fn arms[] = {arm_scalar, arm_scalar, arm_simd16, arm_memcpy};
#define NARMS 4

static double cpu_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *x, int n) {
  qsort(x, n, sizeof(double), cmp_d);
  return n % 2 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

static void fill_src(void) {
  uint32_t s = 505u;
  static const uint32_t sp[] = {0, 0x80000000u, 1u, 0x7f800000u,
                                0x7fc00000u, 0x7f800001u,
                                0xffc12345u, 0xdeadbeefu};
  for (int li = 0; li < LAYERS; li++)
    for (int j = 0; j < NKV; j++)
      for (int i = 0; i < DMAX; i++) {
        s = s * 1664525u + 1013904223u;
        uint32_t b = (s >> 29) == 0 ? sp[(s >> 8) & 7] : s;
        memcpy(&ksrc[li][j][i], &b, 4);
        s = s * 1664525u + 1013904223u;
        b = (s >> 29) == 0 ? sp[(s >> 8) & 7] : s;
        memcpy(&vsrc[li][j][i], &b, 4);
      }
}

static int exact(int d) {
  D = d;
  size_t bytes = (size_t)LAYERS * NKV * CAP * DMAX * 4;
  for (int a = 0; a < NARMS; a++) {
    memset(kcache, 0xa5, bytes); memset(vcache, 0xa5, bytes);
    memset(kref, 0xa5, bytes);   memset(vref, 0xa5, bytes);
    /* reference: scalar into ref arenas (same D layout) */
    arm_scalar((float *)kref, (float *)vref, 7);
    arms[a]((float *)kcache, (float *)vcache, 7);
    if (memcmp(kcache, kref, bytes) || memcmp(vcache, vref, bytes)) {
      printf("EXACT FAIL d=%d arm=%s\n", d, names[a]);
      return 0;
    }
  }
  printf("exact d=%d all arms memcmp+sentinel OK\n", d);
  return 1;
}

int main(void) {
  fill_src();
  int exact_ds[] = {1,15,16,17,31,32,40,63,64,80,96,127,129,192,256};
  for (unsigned i = 0; i < sizeof(exact_ds)/sizeof(int); i++)
    if (!exact(exact_ds[i])) return 1;
  int bench_ds[] = {40, 64, 96, 192, 256};
  const int ROUNDS = 15, REPS = 300;
  for (unsigned di = 0; di < sizeof(bench_ds)/sizeof(int); di++) {
    D = bench_ds[di];
    double t[NARMS][15];
    for (int r = 0; r < ROUNDS; r++)
      for (int o = 0; o < NARMS; o++) {
        int a = (o + r) % NARMS;
        double t0 = cpu_s();
        for (int rep = 0; rep < REPS; rep++)
          arms[a]((float *)kcache, (float *)vcache, rep % CAP);
        t[a][r] = cpu_s() - t0;
      }
    double med[NARMS], ratio[NARMS];
    for (int a = 0; a < NARMS; a++) {
      double tmp[15]; memcpy(tmp, t[a], sizeof(tmp));
      med[a] = median(tmp, ROUNDS);
      double rr[15];
      for (int r = 0; r < ROUNDS; r++) rr[r] = t[0][r] / t[a][r];
      ratio[a] = median(rr, ROUNDS);
    }
    printf("d=%d us/token-equiv:", D);
    for (int a = 0; a < NARMS; a++)
      printf(" %s=%.2f (%.2fx)", names[a],
             med[a] / REPS * 1e6, ratio[a]);
    printf("  memcpy/simd16=%.3f\n", med[2] / med[3]);
    fflush(stdout);
  }
  return 0;
}
