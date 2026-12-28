// s150: KV-cache storage formats for decode attention, Qwen3-0.6B shape
// (28 layers, nq16, nkv8, d128, GQA group 2, pair-share KV loads).
// Variants: f32 (engine today), f16 (s149 lane baseline), q8f (int8,
// per-(layer,kvhead,token) row scale, float dequant), q8i (int8 + integer
// K dot: q quantized u8 offset, vpdpbusd; V float dequant with scale folded
// into the softmax weight), q8m (same but AVX2 maddubs, q range halved to
// avoid epi16 saturation), q8g (int8, one scale per head over all ctx --
// NOT streamable, quality reference only).
// Quality vs f32 on 3 distributions; speed = paired interleaved rounds,
// ratio vs f32 is the claim under sibling contention [VM t1].
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NL = 28, NQ = 16, NKV = 8, D = 128, GRP = NQ / NKV };
enum { V_F32, V_F16, V_Q8F, V_Q8I, V_Q8M, V_Q8G, NV };
static const char *VN[NV] = {"f32", "f16", "q8f", "q8i-vnni", "q8m-maddubs", "q8g-headscale"};

static uint64_t rs = 0x9e3779b97f4a7c15ULL;
static double rnd(void) { // xorshift64* -> [0,1)
  rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
  return (double)((rs * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}
static double gauss(void) {
  static double spare; static int have;
  if (have) { have = 0; return spare; }
  double u = rnd() + 1e-12, v = rnd(), r = sqrt(-2.0 * log(u));
  spare = r * sin(6.283185307179586 * v); have = 1;
  return r * cos(6.283185307179586 * v);
}
static double now_s(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *xalloc(size_t n) {
  void *p = aligned_alloc(64, (n + 63) & ~63ULL);
  if (!p) { fprintf(stderr, "alloc %zu failed\n", n); exit(1); }
  return p;
}

// KV layout [layer][kvhead][ctx][d] for K and V separately, per format.
typedef struct {
  int ctx, layers;
  float *q;            // [layer][nq][d]
  float *K32, *V32;    // reference
  uint16_t *K16, *V16;
  int8_t *K8, *V8;
  float *ks, *vs;      // per-row scales [layer][nkv][ctx]
  float *kgs, *vgs;    // per-head scales [layer][nkv]
  int16_t *krowsum;    // for integer-dot offset correction
  uint8_t *qu8;        // quantized q, full range [layer][nq][d]
  uint8_t *qu8h;       // quantized q, half range (maddubs-safe)
  float *qscale, *qscaleh;
  float *out[NV];      // [layer][nq][d]
  float *scores_ref, *scores_var; // [layer][nq][ctx] for KL (quality pass)
} Data;

static size_t rows(const Data *a) { return (size_t)a->layers * NKV * a->ctx; }

static void gen(Data *a, int dist) {
  size_t R = rows(a);
  for (size_t i = 0; i < (size_t)a->layers * NQ * D; i++) a->q[i] = (float)gauss();
  for (size_t i = 0; i < R * D; i++) {
    a->K32[i] = (float)gauss();
    a->V32[i] = (float)(0.5 * gauss());
  }
  if (dist == 1) { // outlier channels in K (known LLM pattern), mild in q/V
    static const int ch[4] = {3, 17, 64, 100};
    for (size_t r = 0; r < R; r++)
      for (int c = 0; c < 4; c++) a->K32[r * D + ch[c]] *= 8.0f;
    for (size_t r = 0; r < R; r++) a->V32[r * D + 5] *= 6.0f;
    for (size_t h = 0; h < (size_t)a->layers * NQ; h++)
      for (int c = 0; c < 4; c++) a->q[h * D + ch[c]] *= 2.0f;
  } else if (dist == 2) { // heavy-tail tokens (sink-like) + q aligned to some K rows
    for (int l = 0; l < a->layers; l++)
      for (int h = 0; h < NKV; h++)
        for (int s = 0; s < a->ctx; s++) {
          if (rnd() < 0.01) {
            size_t r = ((size_t)l * NKV + h) * a->ctx + s;
            for (int i = 0; i < D; i++) { a->K32[r * D + i] *= 6.0f; a->V32[r * D + i] *= 6.0f; }
          }
        }
    for (int l = 0; l < a->layers; l++)
      for (int j = 0; j < NQ; j++) {
        int s = (int)(rnd() * a->ctx);
        const float *k = &a->K32[(((size_t)l * NKV + j / GRP) * a->ctx + s) * D];
        float *q = &a->q[((size_t)l * NQ + j) * D];
        for (int i = 0; i < D; i++) q[i] = 0.5f * k[i] + 0.5f * q[i];
      }
  }
}

static int8_t quant1(float x, float scale) {
  int v = (int)lrintf(x / scale);
  return (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
}

static void build_formats(Data *a) {
  size_t R = rows(a);
  for (size_t i = 0; i < R * D; i++) {
    a->K16[i] = _cvtss_sh(a->K32[i], _MM_FROUND_TO_NEAREST_INT);
    a->V16[i] = _cvtss_sh(a->V32[i], _MM_FROUND_TO_NEAREST_INT);
  }
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++) {
      float kmax = 0, vmax = 0;
      for (int s = 0; s < a->ctx; s++) {
        size_t r = ((size_t)l * NKV + h) * a->ctx + s;
        float km = 0, vm = 0;
        for (int i = 0; i < D; i++) {
          km = fmaxf(km, fabsf(a->K32[r * D + i]));
          vm = fmaxf(vm, fabsf(a->V32[r * D + i]));
        }
        a->ks[r] = km / 127.0f; a->vs[r] = vm / 127.0f;
        kmax = fmaxf(kmax, km); vmax = fmaxf(vmax, vm);
        int sum = 0;
        for (int i = 0; i < D; i++) {
          a->K8[r * D + i] = quant1(a->K32[r * D + i], a->ks[r]);
          a->V8[r * D + i] = quant1(a->V32[r * D + i], a->vs[r]);
          sum += a->K8[r * D + i];
        }
        a->krowsum[r] = (int16_t)sum;
      }
      a->kgs[l * NKV + h] = kmax / 127.0f;
      a->vgs[l * NKV + h] = vmax / 127.0f;
    }
  // q8g reuses K8/V8 slots? No: needs own values; store in second pass below
  // via separate buffers allocated by caller into K8g/V8g globals.
  for (int l = 0; l < a->layers; l++)
    for (int j = 0; j < NQ; j++) {
      const float *q = &a->q[((size_t)l * NQ + j) * D];
      float m = 0;
      for (int i = 0; i < D; i++) m = fmaxf(m, fabsf(q[i]));
      float sf = m / 127.0f, sh = m / 63.0f;
      a->qscale[l * NQ + j] = sf; a->qscaleh[l * NQ + j] = sh;
      for (int i = 0; i < D; i++) {
        a->qu8[((size_t)l * NQ + j) * D + i] = (uint8_t)(quant1(q[i], sf) + 128);
        a->qu8h[((size_t)l * NQ + j) * D + i] = (uint8_t)(quant1(q[i], sh) + 64);
      }
    }
}
static int8_t *K8g, *V8g;
static void build_q8g(Data *a) {
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++)
      for (int s = 0; s < a->ctx; s++) {
        size_t r = ((size_t)l * NKV + h) * a->ctx + s;
        for (int i = 0; i < D; i++) {
          K8g[r * D + i] = quant1(a->K32[r * D + i], a->kgs[l * NKV + h]);
          V8g[r * D + i] = quant1(a->V32[r * D + i], a->vgs[l * NKV + h]);
        }
      }
}

// ---- kernels: one decode token, all layers, GQA pair-share ----
static float dot_f32(const float *q, const float *k) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  for (int i = 0; i < D; i += 32) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(k + i), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), _mm256_loadu_ps(k + i + 8), a1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 16), _mm256_loadu_ps(k + i + 16), a2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 24), _mm256_loadu_ps(k + i + 24), a3);
  }
  __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
  __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
  __m128 t = _mm_add_ps(lo, hi);
  t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
  return _mm_cvtss_f32(t);
}
static float dot_f16(const float *q, const uint16_t *k) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0;
  for (int i = 0; i < D; i += 16) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                         _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8),
                         _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i + 8))), a1);
  }
  __m256 s = _mm256_add_ps(a0, a1);
  __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
  __m128 t = _mm_add_ps(lo, hi);
  t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
  return _mm_cvtss_f32(t);
}
static float dot_q8f(const float *q, const int8_t *k, float scale) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0;
  __m256 sc = _mm256_set1_ps(scale);
  for (int i = 0; i < D; i += 16) {
    __m128i b0 = _mm_loadl_epi64((const __m128i *)(k + i));
    __m128i b1 = _mm_loadl_epi64((const __m128i *)(k + i + 8));
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), sc), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8),
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), sc), a1);
  }
  __m256 s = _mm256_add_ps(a0, a1);
  __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
  __m128 t = _mm_add_ps(lo, hi);
  t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
  return _mm_cvtss_f32(t);
}
static int dot_q8i(const uint8_t *qu, const int8_t *k) { // vpdpbusd, u8 x s8
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < D; i += 32)
    acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256((const __m256i *)(qu + i)),
                              _mm256_loadu_si256((const __m256i *)(k + i)));
  __m128i lo = _mm256_castsi256_si128(acc), hi = _mm256_extracti128_si256(acc, 1);
  __m128i t = _mm_add_epi32(lo, hi);
  t = _mm_hadd_epi32(t, t); t = _mm_hadd_epi32(t, t);
  return _mm_cvtsi128_si32(t);
}
static int dot_q8m(const uint8_t *qu, const int8_t *k) { // AVX2 maddubs+madd
  __m256i acc = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  for (int i = 0; i < D; i += 32) {
    __m256i p = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qu + i)),
                                     _mm256_loadu_si256((const __m256i *)(k + i)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
  }
  __m128i lo = _mm256_castsi256_si128(acc), hi = _mm256_extracti128_si256(acc, 1);
  __m128i t = _mm_add_epi32(lo, hi);
  t = _mm_hadd_epi32(t, t); t = _mm_hadd_epi32(t, t);
  return _mm_cvtsi128_si32(t);
}

static void vacc_f32(float *o, const float *v, float w) {
  __m256 wv = _mm256_set1_ps(w);
  for (int i = 0; i < D; i += 8)
    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o + i)));
}
static void vacc_f16(float *o, const uint16_t *v, float w) {
  __m256 wv = _mm256_set1_ps(w);
  for (int i = 0; i < D; i += 8)
    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i))),
                                            _mm256_loadu_ps(o + i)));
}
static void vacc_q8(float *o, const int8_t *v, float w) { // w already includes row scale
  __m256 wv = _mm256_set1_ps(w);
  for (int i = 0; i < D; i += 8) {
    __m128i b = _mm_loadl_epi64((const __m128i *)(v + i));
    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                                            _mm256_loadu_ps(o + i)));
  }
}

static float *scores_buf; // [GRP][ctx]
static void attn(Data *a, int var, int keep_scores) {
  const float scale = 1.0f / sqrtf((float)D);
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++) {
      size_t base = ((size_t)l * NKV + h) * a->ctx;
      for (int g = 0; g < GRP; g++) {
        int j = h * GRP + g;
        const float *q = &a->q[((size_t)l * NQ + j) * D];
        float *sc = scores_buf + (size_t)g * a->ctx;
        for (int s = 0; s < a->ctx; s++) {
          size_t r = base + s;
          float d;
          switch (var) {
          case V_F32: d = dot_f32(q, &a->K32[r * D]); break;
          case V_F16: d = dot_f16(q, &a->K16[r * D]); break;
          case V_Q8F: d = dot_q8f(q, &a->K8[r * D], a->ks[r]); break;
          case V_Q8G: d = dot_q8f(q, &K8g[r * D], a->kgs[l * NKV + h]); break;
          case V_Q8I: {
            int id = dot_q8i(&a->qu8[((size_t)l * NQ + j) * D], &a->K8[r * D]);
            d = (float)(id - 128 * a->krowsum[r]) * a->qscale[l * NQ + j] * a->ks[r];
            break;
          }
          default: { // V_Q8M
            int id = dot_q8m(&a->qu8h[((size_t)l * NQ + j) * D], &a->K8[r * D]);
            d = (float)(id - 64 * a->krowsum[r]) * a->qscaleh[l * NQ + j] * a->ks[r];
            break;
          }
          }
          sc[s] = d * scale;
        }
        if (keep_scores) {
          float *dst = (var == V_F32 ? a->scores_ref : a->scores_var) +
                       ((size_t)l * NQ + j) * a->ctx;
          memcpy(dst, sc, a->ctx * sizeof(float));
        }
        float m = -1e30f;
        for (int s = 0; s < a->ctx; s++) m = fmaxf(m, sc[s]);
        float den = 0;
        for (int s = 0; s < a->ctx; s++) { sc[s] = expf(sc[s] - m); den += sc[s]; }
        float inv = 1.0f / den;
        float *o = &a->out[var][((size_t)l * NQ + j) * D];
        memset(o, 0, D * sizeof(float));
        for (int s = 0; s < a->ctx; s++) {
          size_t r = base + s;
          float w = sc[s] * inv;
          switch (var) {
          case V_F32: vacc_f32(o, &a->V32[r * D], w); break;
          case V_F16: vacc_f16(o, &a->V16[r * D], w); break;
          case V_Q8G: vacc_q8(o, &V8g[r * D], w * a->vgs[l * NKV + h]); break;
          default: vacc_q8(o, &a->V8[r * D], w * a->vs[r]); break;
          }
        }
      }
    }
}

static int cmp_d(const void *x, const void *y) {
  double a = *(const double *)x, b = *(const double *)y;
  return (a > b) - (a < b);
}
static double median(double *v, int n) {
  qsort(v, n, sizeof(double), cmp_d);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void quality(Data *a, int dist) {
  static const char *DN[3] = {"gauss", "outlier-chan", "heavy-tail+sink"};
  gen(a, dist); build_formats(a); build_q8g(a);
  attn(a, V_F32, 1);
  printf("quality ctx=%d layers=%d dist=%s (vs f32)\n", a->ctx, a->layers, DN[dist]);
  printf("%-14s %8s %8s %9s %9s %9s %9s\n", "variant", "cos_min", "cos_mean",
         "relL2", "maxrel", "scoreErr", "KL_max");
  for (int var = 1; var < NV; var++) {
    attn(a, var, 1);
    double cosmin = 2, cossum = 0, num = 0, den = 0, maxdiff = 0, maxref = 0;
    int heads = a->layers * NQ;
    for (int hd = 0; hd < heads; hd++) {
      double dot = 0, nr = 0, nv = 0;
      for (int i = 0; i < D; i++) {
        double r = a->out[V_F32][(size_t)hd * D + i], v = a->out[var][(size_t)hd * D + i];
        dot += r * v; nr += r * r; nv += v * v;
        num += (r - v) * (r - v); den += r * r;
        maxdiff = fmax(maxdiff, fabs(r - v)); maxref = fmax(maxref, fabs(r));
      }
      double c = dot / sqrt(nr * nv + 1e-30);
      cosmin = fmin(cosmin, c); cossum += c;
    }
    double serr = 0, klmax = 0;
    for (int hd = 0; hd < heads; hd++) {
      const float *sr = a->scores_ref + (size_t)hd * a->ctx;
      const float *sv = a->scores_var + (size_t)hd * a->ctx;
      double mr = -1e30, mv = -1e30;
      for (int s = 0; s < a->ctx; s++) {
        serr = fmax(serr, fabs((double)sr[s] - sv[s]));
        mr = fmax(mr, sr[s]); mv = fmax(mv, sv[s]);
      }
      double dr = 0, dv = 0;
      for (int s = 0; s < a->ctx; s++) { dr += exp(sr[s] - mr); dv += exp(sv[s] - mv); }
      double kl = 0;
      for (int s = 0; s < a->ctx; s++) {
        double pr = exp(sr[s] - mr) / dr, pv = exp(sv[s] - mv) / dv;
        if (pr > 1e-12) kl += pr * log(pr / fmax(pv, 1e-300));
      }
      klmax = fmax(klmax, kl);
    }
    printf("%-14s %8.5f %8.5f %9.2e %9.2e %9.4f %9.2e\n", VN[var], cosmin,
           cossum / heads, sqrt(num / den), maxdiff / maxref, serr, klmax);
  }
}

static void bench(Data *a, int rounds, int passes) {
  gen(a, 0); build_formats(a); build_q8g(a);
  double *t[NV], *ratio[NV];
  for (int v = 0; v < NV; v++) {
    t[v] = malloc(rounds * sizeof(double));
    ratio[v] = malloc(rounds * sizeof(double));
    attn(a, v, 0); // warm
  }
  for (int r = 0; r < rounds; r++) {
    for (int k = 0; k < NV; k++) {
      int v = (k + r) % NV; // rotate order
      double t0 = now_s();
      for (int p = 0; p < passes; p++) attn(a, v, 0);
      t[v][r] = (now_s() - t0) / passes;
    }
    for (int v = 0; v < NV; v++) ratio[v][r] = t[V_F32][r] / t[v][r];
  }
  double chk = 0;
  for (int v = 0; v < NV; v++)
    for (size_t i = 0; i < (size_t)a->layers * NQ * D; i += 97) chk += a->out[v][i];
  printf("bench ctx=%d layers=%d passes=%d rounds=%d checksum=%.4f\n",
         a->ctx, a->layers, passes, rounds, chk);
  printf("%-14s %10s %12s %10s\n", "variant", "ms/tok", "pairedRatio", "minRatio");
  double bestbase = 1e30;
  for (int r = 0; r < rounds; r++) bestbase = fmin(bestbase, t[V_F32][r]);
  for (int v = 0; v < NV; v++) {
    double med_t = median(t[v], rounds) * 1e3;
    double med_r = median(ratio[v], rounds);
    double best = t[v][0]; // t sorted by median()
    printf("%-14s %10.3f %12.3f %10.3f\n", VN[v], med_t, med_r, bestbase / best);
    free(t[v]); free(ratio[v]);
  }
}

// cost of quantizing one new token's K+V rows (all layers/heads) on write
static void quant_cost(void) {
  static float src[NL * NKV * 2 * D];
  static int8_t dst8[NL * NKV * 2 * D];
  static uint16_t dst16[NL * NKV * 2 * D];
  for (size_t i = 0; i < sizeof(src) / sizeof(float); i++) src[i] = (float)gauss();
  const int reps = 20000;
  double t0 = now_s(); volatile float sink = 0;
  for (int r = 0; r < reps; r++)
    for (int row = 0; row < NL * NKV * 2; row++) {
      const float *x = src + (size_t)row * D;
      float m = 0;
      for (int i = 0; i < D; i++) m = fmaxf(m, fabsf(x[i]));
      float sc = m / 127.0f; sink += sc;
      for (int i = 0; i < D; i++) dst8[(size_t)row * D + i] = quant1(x[i], sc);
    }
  double q8 = (now_s() - t0) / reps * 1e6;
  t0 = now_s();
  for (int r = 0; r < reps; r++) {
    for (size_t i = 0; i < sizeof(src) / sizeof(float); i++)
      dst16[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT);
    sink += dst16[12345 + r];
  }
  double f16 = (now_s() - t0) / reps * 1e6;
  printf("quantize-on-write per token (28L x 8kv x K+V): q8 %.2f us, f16 %.2f us (sink %.1f %d %u)\n",
         q8, f16, (double)sink, dst8[12345], dst16[12345]);
}

int main(void) {
  printf("bytes/token KV storage (28L x 8kv x 2 x d128): f32 %d, f16 %d, "
         "q8+scalef32 %d, q8+scalef16 %d, q8i(+rowsum16 K) %d\n",
         NL * NKV * 2 * D * 4, NL * NKV * 2 * D * 2,
         NL * NKV * 2 * (D + 4), NL * NKV * 2 * (D + 2),
         NL * NKV * (2 * (D + 4) + 2));
  // ctx1024 full 28 layers; ctx4096 at 7 layers x4 passes (same traffic,
  // RAM cap under sibling load) -- streaming either way (>>L3).
  struct { int ctx, layers, rounds, passes; } cfgs[2] = {
      {1024, NL, 15, 1}, {4096, 7, 9, 4}};
  for (int c = 0; c < 2; c++) {
    Data a = {0};
    a.ctx = cfgs[c].ctx; a.layers = cfgs[c].layers;
    size_t R = rows(&a);
    a.q = xalloc((size_t)a.layers * NQ * D * 4);
    a.K32 = xalloc(R * D * 4); a.V32 = xalloc(R * D * 4);
    a.K16 = xalloc(R * D * 2); a.V16 = xalloc(R * D * 2);
    a.K8 = xalloc(R * D); a.V8 = xalloc(R * D);
    K8g = xalloc(R * D); V8g = xalloc(R * D);
    a.ks = xalloc(R * 4); a.vs = xalloc(R * 4);
    a.kgs = xalloc((size_t)a.layers * NKV * 4); a.vgs = xalloc((size_t)a.layers * NKV * 4);
    a.krowsum = xalloc(R * 2);
    a.qu8 = xalloc((size_t)a.layers * NQ * D); a.qu8h = xalloc((size_t)a.layers * NQ * D);
    a.qscale = xalloc((size_t)a.layers * NQ * 4); a.qscaleh = xalloc((size_t)a.layers * NQ * 4);
    for (int v = 0; v < NV; v++) a.out[v] = xalloc((size_t)a.layers * NQ * D * 4);
    a.scores_ref = xalloc((size_t)a.layers * NQ * a.ctx * 4);
    a.scores_var = xalloc((size_t)a.layers * NQ * a.ctx * 4);
    scores_buf = xalloc((size_t)GRP * a.ctx * 4);
    for (int dist = 0; dist < 3; dist++) quality(&a, dist);
    bench(&a, cfgs[c].rounds, cfgs[c].passes);
    // leak per-config allocations (process exit); avoids free-list churn
  }
  quant_cost();
  return 0;
}
