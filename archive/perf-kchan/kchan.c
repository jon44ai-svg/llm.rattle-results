// s216: kchan128 KV attention bench vs f16, Qwen3-0.6B shape
// (28L nq16 nkv8 d128 GQA2). K int8 codes stored u8 (+128), scale per
// (layer,kvhead,128-token block,channel); V int8 per-row scale.
// Variants: f16; kchan-f (q prescaled by channel scales per block,
// float dequant dot); kchan-i{4,8,16} (prescaled q quantized +-127 per
// channel-group, vpdpbusd integer dot, -128*sum(qs) offset correction,
// no K rowsum stored); kchan-m8 (same, +-63, maddubs AVX2 path).
// Paired interleaved rounds [VM t1]; ratio vs f16 is the claim under
// sibling contention. Synthetic data (speed only; quality = replay.py
// on s203 real-KV dumps).
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NL = 28, NQ = 16, NKV = 8, D = 128, GRP = 2, BLK = 128 };
enum { V_F16, V_KF, V_I4, V_I8, V_I16, V_M8, V_F16KVQ8, V_I4VF16, NV };
static const char *VN[NV] = {"f16", "kchan128-f", "kchan128-i127g4",
                             "kchan128-i127g8", "kchan128-i127g16", "kchan128-m63g8",
                             "f16K-vq8", "kchan128-i127g4-vf16"};
static const int VG[NV] = {0, 0, 4, 8, 16, 8, 0, 4};
static const int VL[NV] = {0, 0, 127, 127, 127, 63, 0, 127};

static uint64_t rs = 0x123456789abcdefULL;
static double rnd(void) {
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

typedef struct {
  int ctx, layers, nblk;
  float *q;                 // [layer][nq][d]
  uint16_t *K16, *V16;      // [layer][nkv][ctx][d]
  uint8_t *K8u;             // K codes +128
  uint8_t *K8p4, *K8p8;     // K codes channel-permuted for g4/g8 single-acc dpbusd
  int8_t *V8;
  float *kscale;            // [layer][nkv][nblk][d]
  float *vscale;            // [layer][nkv][ctx]
  float *out[NV];           // [layer][nq][d]
} Data;

static int8_t quant1(float x, float scale) {
  int v = (int)lrintf(x / scale);
  return (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
}

static void build(Data *a) {
  size_t rows = (size_t)a->layers * NKV * a->ctx;
  for (size_t i = 0; i < (size_t)a->layers * NQ * D; i++) a->q[i] = (float)gauss();
  // K with per-channel magnitude spread (outlier channels, s203-like);
  // V plain. Values only affect quantization, not kernel timing shape.
  float *K = xalloc(rows * D * 4), *V = xalloc(rows * D * 4);
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++) {
      float chf[D];
      for (int c = 0; c < D; c++) chf[c] = expf((float)(1.1 * gauss()));
      for (int s = 0; s < a->ctx; s++) {
        size_t r = ((size_t)l * NKV + h) * a->ctx + s;
        for (int c = 0; c < D; c++) {
          K[r * D + c] = (float)gauss() * chf[c];
          V[r * D + c] = (float)(0.5 * gauss());
        }
      }
    }
  for (size_t i = 0; i < rows * D; i++) {
    a->K16[i] = _cvtss_sh(K[i], _MM_FROUND_TO_NEAREST_INT);
    a->V16[i] = _cvtss_sh(V[i], _MM_FROUND_TO_NEAREST_INT);
  }
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++) {
      for (int b = 0; b < a->nblk; b++) {
        float *ks = &a->kscale[(((size_t)l * NKV + h) * a->nblk + b) * D];
        for (int c = 0; c < D; c++) {
          float m = 0;
          for (int s = b * BLK; s < (b + 1) * BLK && s < a->ctx; s++)
            m = fmaxf(m, fabsf(K[(((size_t)l * NKV + h) * a->ctx + s) * D + c]));
          ks[c] = m / 127.0f;
        }
        for (int s = b * BLK; s < (b + 1) * BLK && s < a->ctx; s++) {
          size_t r = ((size_t)l * NKV + h) * a->ctx + s;
          for (int c = 0; c < D; c++)
            a->K8u[r * D + c] = (uint8_t)(quant1(K[r * D + c], ks[c] > 0 ? ks[c] : 1) + 128);
        }
      }
      for (int s = 0; s < a->ctx; s++) {
        size_t r = ((size_t)l * NKV + h) * a->ctx + s;
        float m = 0;
        for (int c = 0; c < D; c++) m = fmaxf(m, fabsf(V[r * D + c]));
        a->vscale[r] = m / 127.0f;
        for (int c = 0; c < D; c++) a->V8[r * D + c] = quant1(V[r * D + c], a->vscale[r]);
      }
    }
  // Channel permutations: vpdpbusd acc lane l sums bytes 4l..4l+3 of
  // each 32B chunk. Permute stored K (free at quantize-on-write) so
  // lanes are group-pure: g4 lane pair (2g,2g+1), g8 lane g. Then one
  // acc over 4 chunks, no per-group reduction. q prep permutes qsf.
  for (size_t r = 0; r < rows; r++)
    for (int c = 0; c < D; c++) {
      int g4 = c / 32, w4 = c % 32;
      int p4 = (w4 / 8) * 32 + (2 * g4 + (w4 / 4) % 2) * 4 + w4 % 4;
      a->K8p4[r * D + p4] = a->K8u[r * D + c];
      int g8 = c / 16, w8 = c % 16;
      int p8 = (w8 / 4) * 32 + g8 * 4 + w8 % 4;
      a->K8p8[r * D + p8] = a->K8u[r * D + c];
    }
  free(K); free(V);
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
  __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
  return _mm_cvtss_f32(t);
}
// q prescaled (q_c*kscale_c); K codes u8 = signed+128, so subtract
// 128*sum(qsf) once per row (caller folds into score via qsum arg).
static float dot_kf(const float *qsf, const uint8_t *k) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0;
  const __m256i off = _mm256_set1_epi32(128);
  for (int i = 0; i < D; i += 16) {
    __m128i b0 = _mm_loadl_epi64((const __m128i *)(k + i));
    __m128i b1 = _mm_loadl_epi64((const __m128i *)(k + i + 8));
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qsf + i),
                         _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(b0), off)), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qsf + i + 8),
                         _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(b1), off)), a1);
  }
  __m256 s = _mm256_add_ps(a0, a1);
  __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
  return _mm_cvtss_f32(t);
}
// Integer dot, G channel groups each with own q scale. qs signed;
// K u8. score = sum_g qscale_g * (sum_{c in g} qs_c*K8u_c - 128*sum qs_g)
static float dot_ki(const int8_t *qs, const float *qscale, const int *qsum,
                    const uint8_t *k, int G, int maddubs) {
  int seg = D / G;
  float total = 0;
  for (int g = 0; g < G; g++) {
    const uint8_t *kg = k + g * seg;
    const int8_t *qg = qs + g * seg;
    int acc32 = 0;
    if (seg >= 32) {
      __m256i acc = _mm256_setzero_si256();
      for (int i = 0; i < seg; i += 32) {
        __m256i kv = _mm256_loadu_si256((const __m256i *)(kg + i));
        __m256i qv = _mm256_loadu_si256((const __m256i *)(qg + i));
        if (maddubs) { // u8 x s8 pairs -> i16 (qs +-63: no saturation)
          __m256i p = _mm256_maddubs_epi16(kv, qv);
          acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
        } else {       // vpdpbusd u8 x s8 -> i32 lanes
          acc = _mm256_dpbusd_epi32(acc, kv, qv);
        }
      }
      __m128i t = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
      t = _mm_hadd_epi32(t, t); t = _mm_hadd_epi32(t, t);
      acc32 = _mm_cvtsi128_si32(t);
    } else { // seg 16 or 8: one 128-bit op, lanes are 4-channel sums
      __m128i kv = seg == 16 ? _mm_loadu_si128((const __m128i *)kg)
                             : _mm_loadl_epi64((const __m128i *)kg);
      __m128i qv = seg == 16 ? _mm_loadu_si128((const __m128i *)qg)
                             : _mm_loadl_epi64((const __m128i *)qg);
      __m128i acc;
      if (maddubs) {
        __m128i p = _mm_maddubs_epi16(kv, qv);
        acc = _mm_madd_epi16(p, _mm_set1_epi16(1));
      } else {
        acc = _mm_dpbusd_epi32(_mm_setzero_si128(), kv, qv);
      }
      __m128i t = _mm_hadd_epi32(acc, acc); t = _mm_hadd_epi32(t, t);
      acc32 = _mm_cvtsi128_si32(t);
    }
    total += qscale[g] * (float)(acc32 - 128 * qsum[g]);
  }
  return total;
}

// Permuted layout (see build): single acc, lanes group-pure.
static float dot_i4(const int8_t *qs, const float *qscale, const int *qsum,
                    const uint8_t *k) {
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < D; i += 32)
    acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256((const __m256i *)(k + i)),
                              _mm256_loadu_si256((const __m256i *)(qs + i)));
  __m256i h = _mm256_hadd_epi32(acc, acc);
  int lane[8];
  _mm256_storeu_si256((__m256i *)lane, h);
  // group sums: lane[0], lane[1], lane[4], lane[5]
  return qscale[0] * (float)(lane[0] - 128 * qsum[0]) +
         qscale[1] * (float)(lane[1] - 128 * qsum[1]) +
         qscale[2] * (float)(lane[4] - 128 * qsum[2]) +
         qscale[3] * (float)(lane[5] - 128 * qsum[3]);
}
static float dot_i8(const int8_t *qs, const float *qscale, const int *qsum,
                    const uint8_t *k) {
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < D; i += 32)
    acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256((const __m256i *)(k + i)),
                              _mm256_loadu_si256((const __m256i *)(qs + i)));
  int lane[8];
  _mm256_storeu_si256((__m256i *)lane, acc);
  float total = 0;
  for (int g = 0; g < 8; g++) total += qscale[g] * (float)(lane[g] - 128 * qsum[g]);
  return total;
}
static void vacc_f16(float *o, const uint16_t *v, float w) {
  __m256 wv = _mm256_set1_ps(w);
  for (int i = 0; i < D; i += 8)
    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i))),
                                            _mm256_loadu_ps(o + i)));
}
static void vacc_q8(float *o, const int8_t *v, float w) { // w includes vscale
  __m256 wv = _mm256_set1_ps(w);
  for (int i = 0; i < D; i += 16) {
    __m128i b = _mm_loadu_si128((const __m128i *)(v + i));
    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                                            _mm256_loadu_ps(o + i)));
    _mm256_storeu_ps(o + i + 8, _mm256_fmadd_ps(wv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))),
                                                _mm256_loadu_ps(o + i + 8)));
  }
}

static float *scores_buf; // [GRP][ctx]
static void attn(Data *a, int var) {
  const float scale = 1.0f / sqrtf((float)D);
  int G = VG[var], lev = VL[var];
  for (int l = 0; l < a->layers; l++)
    for (int h = 0; h < NKV; h++) {
      size_t base = ((size_t)l * NKV + h) * a->ctx;
      // scores per GQA head, block by block (q prep amortized /128 rows)
      for (int b = 0; b < a->nblk; b++) {
        int s0 = b * BLK, s1 = s0 + BLK < a->ctx ? s0 + BLK : a->ctx;
        float qsf[GRP][D + 16]; int8_t qs[GRP][D + 16]; // pad: g16 seg8 quantize writes 16
        float qscale[GRP][16]; int qsum[GRP][16]; float qfsum[GRP];
        if (var != V_F16 && var != V_F16KVQ8) {
          const float *ks = &a->kscale[(((size_t)l * NKV + h) * a->nblk + b) * D];
          for (int g = 0; g < GRP; g++) {
            const float *q = &a->q[((size_t)l * NQ + h * GRP + g) * D];
            qfsum[g] = 0;
            if (var == V_I4 || var == V_I8 || var == V_I4VF16) {
              // qsf in permuted channel order matching K8p4/K8p8;
              // group of position p: g4 (p/4)%4... lane=p/4%8, group=lane/2 (g4) or lane (g8)
              for (int p = 0; p < D; p++) {
                int lane = (p / 4) % 8, chunk = p / 32, j = p % 4, c;
                if (var != V_I8) c = (lane / 2) * 32 + chunk * 8 + (lane % 2) * 4 + j;
                else c = lane * 16 + chunk * 4 + j;
                qsf[g][p] = q[c] * ks[c];
              }
            } else
              for (int c = 0; c < D; c++) { qsf[g][c] = q[c] * ks[c]; qfsum[g] += qsf[g][c]; }
            if (G) {
              int seg = D / G;
              // permuted variants: group gg positions are strided;
              // collect amax/scale first, quantize in position order below
              if (var == V_I4 || var == V_I8 || var == V_I4VF16) {
                float am[8] = {0};
                for (int p = 0; p < D; p++) {
                  int gg = var != V_I8 ? ((p / 4) % 8) / 2 : (p / 4) % 8;
                  am[gg] = fmaxf(am[gg], fabsf(qsf[g][p]));
                }
                float invp[D];
                for (int gg = 0; gg < G; gg++) { qscale[g][gg] = am[gg] / (float)lev; qsum[g][gg] = 0; }
                for (int p = 0; p < D; p++) {
                  int gg = var != V_I8 ? ((p / 4) % 8) / 2 : (p / 4) % 8;
                  invp[p] = qscale[g][gg] > 0 ? 1.0f / qscale[g][gg] : 0;
                }
                for (int c = 0; c < D; c += 16) {
                  __m256i e0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qsf[g] + c), _mm256_loadu_ps(invp + c)));
                  __m256i e1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qsf[g] + c + 8), _mm256_loadu_ps(invp + c + 8)));
                  __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(e0), _mm256_extracti128_si256(e0, 1));
                  __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(e1), _mm256_extracti128_si256(e1, 1));
                  _mm_storeu_si128((__m128i *)(qs[g] + c), _mm_packs_epi16(p16, q16));
                }
                for (int p = 0; p < D; p++) {
                  int gg = var != V_I8 ? ((p / 4) % 8) / 2 : (p / 4) % 8;
                  qsum[g][gg] += qs[g][p];
                }
              } else
              for (int gg = 0; gg < G; gg++) {
                float m = 0;
                for (int c = gg * seg; c < (gg + 1) * seg; c++) m = fmaxf(m, fabsf(qsf[g][c]));
                qscale[g][gg] = m / (float)lev;
                float inv = qscale[g][gg] > 0 ? 1.0f / qscale[g][gg] : 0;
                __m256 invv = _mm256_set1_ps(inv);
                for (int c = gg * seg; c < (gg + 1) * seg; c += 16) {
                  __m256i e0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qsf[g] + c), invv));
                  __m256i e1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qsf[g] + c + 8), invv));
                  __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(e0), _mm256_extracti128_si256(e0, 1));
                  __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(e1), _mm256_extracti128_si256(e1, 1));
                  __m128i p8 = _mm_packs_epi16(p16, q16); // saturates to +-127 (lev<=127)
                  _mm_storeu_si128((__m128i *)(qs[g] + c), p8);
                }
                qsum[g][gg] = 0;
                for (int c = gg * seg; c < (gg + 1) * seg; c++) qsum[g][gg] += qs[g][c];
              }
            }
          }
        }
        for (int g = 0; g < GRP; g++) {
          const float *q = &a->q[((size_t)l * NQ + h * GRP + g) * D];
          float *sc = scores_buf + (size_t)g * a->ctx;
          for (int s = s0; s < s1; s++) {
            size_t r = base + s;
            float v;
            if (var == V_F16 || var == V_F16KVQ8) v = dot_f16(q, &a->K16[r * D]);
            else if (var == V_KF) v = dot_kf(qsf[g], &a->K8u[r * D]) - 128.0f * qfsum[g];
            else if (var == V_I4 || var == V_I4VF16) v = dot_i4(qs[g], qscale[g], qsum[g], &a->K8p4[r * D]);
            else if (var == V_I8) v = dot_i8(qs[g], qscale[g], qsum[g], &a->K8p8[r * D]);
            else v = dot_ki(qs[g], qscale[g], qsum[g], &a->K8u[r * D], G, var == V_M8);
            sc[s] = v * scale;
          }
        }
      }
      for (int g = 0; g < GRP; g++) {
        float *sc = scores_buf + (size_t)g * a->ctx;
        float m = -1e30f;
        for (int s = 0; s < a->ctx; s++) m = fmaxf(m, sc[s]);
        float sum = 0;
        for (int s = 0; s < a->ctx; s++) { sc[s] = expf(sc[s] - m); sum += sc[s]; }
        float *o = &a->out[var][((size_t)l * NQ + h * GRP + g) * D];
        memset(o, 0, D * 4);
        for (int s = 0; s < a->ctx; s++) {
          size_t r = base + s;
          float w = sc[s] / sum;
          if (var == V_F16 || var == V_I4VF16) vacc_f16(o, &a->V16[r * D], w);
          else vacc_q8(o, &a->V8[r * D], w * a->vscale[r]);
        }
      }
    }
}

static int cmpd(const void *x, const void *y) {
  double d = *(const double *)x - *(const double *)y;
  return d < 0 ? -1 : d > 0;
}

static void run_ctx(int ctx, int layers, int passes, int rounds) {
  Data a; a.ctx = ctx; a.layers = layers; a.nblk = (ctx + BLK - 1) / BLK;
  size_t rows = (size_t)layers * NKV * ctx;
  a.q = xalloc((size_t)layers * NQ * D * 4);
  a.K16 = xalloc(rows * D * 2); a.V16 = xalloc(rows * D * 2);
  a.K8u = xalloc(rows * D); a.K8p4 = xalloc(rows * D); a.K8p8 = xalloc(rows * D); a.V8 = xalloc(rows * D);
  a.kscale = xalloc((size_t)layers * NKV * a.nblk * D * 4);
  a.vscale = xalloc(rows * 4);
  for (int v = 0; v < NV; v++) a.out[v] = xalloc((size_t)layers * NQ * D * 4);
  scores_buf = xalloc((size_t)GRP * ctx * 4);
  build(&a);
  for (int v = 0; v < NV; v++) attn(&a, v); // warm + correctness checksum
  printf("ctx=%d layers=%d passes=%d rounds=%d\n", ctx, layers, passes, rounds);
  for (int v = 0; v < NV; v++) {
    double cs = 0;
    for (size_t i = 0; i < (size_t)layers * NQ * D; i++) cs += a.out[v][i];
    printf("  checksum %-16s %.4f\n", VN[v], cs);
  }
  double *ratio[NV], *absms[NV];
  for (int v = 0; v < NV; v++) { ratio[v] = malloc(rounds * 8); absms[v] = malloc(rounds * 8); }
  for (int rd = 0; rd < rounds; rd++) {
    double t[NV];
    for (int k = 0; k < NV; k++) {
      int v = (k + rd) % NV; // rotate order
      double t0 = now_s();
      for (int p = 0; p < passes; p++) attn(&a, v);
      t[v] = now_s() - t0;
    }
    for (int v = 0; v < NV; v++) { ratio[v][rd] = t[V_F16] / t[v]; absms[v][rd] = t[v] * 1e3; }
  }
  for (int v = 0; v < NV; v++) {
    qsort(ratio[v], rounds, 8, cmpd); qsort(absms[v], rounds, 8, cmpd);
    printf("  %-16s paired vs f16 median %.3f min %.3f max %.3f | median %.2f ms/step-equiv\n",
           VN[v], ratio[v][rounds / 2], ratio[v][0], ratio[v][rounds - 1], absms[v][rounds / 2]);
  }
  free(scores_buf);
}

int main(void) {
  printf("bytes/token: f16 %d | kchan128-vtok %d (K8 %d + Kscale %d + V8 %d + Vscale %d) | "
         "kchan128-vf16 %d | f32 %d\n",
         NL * NKV * 2 * D * 2,
         NL * NKV * (D + D * 4 / BLK + D + 4), NL * NKV * D, NL * NKV * D * 4 / BLK,
         NL * NKV * D, NL * NKV * 4,
         NL * NKV * (D + D * 4 / BLK + D * 2), NL * NKV * 2 * D * 4);
  run_ctx(1024, NL, 1, 15);
  run_ctx(4096, 7, 4, 9);
  return 0;
}
