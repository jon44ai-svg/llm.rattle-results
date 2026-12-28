// s471: decode argmax fuse epilogue price, paired. Mirrors
// argmax_r32_q6 (engine-v19-kvauto-decode2/engine.rt:1678):
// 4748 groups x 32 lanes, bv init -1e6, bi init 0, cur=[0..31]
// +=32/group, v=out_acc+bias, strict-> select bv/bi, final
// reduce smallest-index tie-break. AVX2: 32 lanes = 4x __m256.
// Variants: cur | curAA | split (bias only groups>=4738) |
// nobias (bound, not exact alone) | unfused (store logits +
// separate argmax_masked_simd pass). Exact vs scalar oracle.
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB 151936
#define GROUPS (VOCAB / 32)          // 4748
#define FIRST_MASKED_GROUP 4738      // measured: masked ids 151643..
#define NBUF 32

static int reduce32(const float *vals, const int *idxs) {
  int best = idxs[0];
  float bv = vals[0];
  for (int lane = 1; lane < 32; lane++)
    if (vals[lane] > bv || (vals[lane] == bv && idxs[lane] < best)) {
      bv = vals[lane];
      best = idxs[lane];
    }
  return best;
}

// mode: 0 cur (bias all groups) | 1 split | 2 nobias
// in==NULL: synthesize out_acc in-register (acc += inc), timing.
// in!=NULL: out_acc = in[rg*32..], exactness.
static int fused(const float *in, const float *bias, int mode,
                 int first_masked_group) {
  __m256 bv[4], bi[4], cur[4], acc[4], inc[4];
  const __m256 step = _mm256_set1_ps(0); // placeholder, set below
  (void)step;
  __m256i stepi = _mm256_set1_epi32(32);
  for (int q = 0; q < 4; q++) {
    bv[q] = _mm256_set1_ps(-1000000.0f);
    bi[q] = _mm256_castsi256_ps(_mm256_setzero_si256());
    cur[q] = _mm256_castsi256_ps(_mm256_setr_epi32(
        q * 8, q * 8 + 1, q * 8 + 2, q * 8 + 3, q * 8 + 4, q * 8 + 5,
        q * 8 + 6, q * 8 + 7));
    acc[q] = _mm256_setr_ps(q * 8 * 0.001f, (q * 8 + 1) * 0.001f,
                            (q * 8 + 2) * 0.001f, (q * 8 + 3) * 0.001f,
                            (q * 8 + 4) * 0.001f, (q * 8 + 5) * 0.001f,
                            (q * 8 + 6) * 0.001f, (q * 8 + 7) * 0.001f);
    // inc varies per lane so the running max moves across lanes;
    // values stay O(1) over 4748 groups.
    inc[q] = _mm256_setr_ps(
        0.00011f * (1 + ((q * 8) % 7)), 0.00011f * (1 + ((q * 8 + 1) % 7)),
        0.00011f * (1 + ((q * 8 + 2) % 7)), 0.00011f * (1 + ((q * 8 + 3) % 7)),
        0.00011f * (1 + ((q * 8 + 4) % 7)), 0.00011f * (1 + ((q * 8 + 5) % 7)),
        0.00011f * (1 + ((q * 8 + 6) % 7)), 0.00011f * (1 + ((q * 8 + 7) % 7)));
  }
  for (int rg = 0; rg < GROUPS; rg++) {
    int use_bias = (mode == 0) || (mode == 1 && rg >= first_masked_group);
    for (int q = 0; q < 4; q++) {
      __m256 v;
      if (in) {
        v = _mm256_loadu_ps(in + rg * 32 + q * 8);
      } else {
        acc[q] = _mm256_add_ps(acc[q], inc[q]);
        v = acc[q];
      }
      if (use_bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + rg * 32 + q * 8));
      __m256 m = _mm256_cmp_ps(v, bv[q], _CMP_GT_OQ);
      bv[q] = _mm256_blendv_ps(bv[q], v, m);
      bi[q] = _mm256_blendv_ps(bi[q], cur[q], m);
      cur[q] = _mm256_castsi256_ps(
          _mm256_add_epi32(_mm256_castps_si256(cur[q]), stepi));
    }
  }
  float vals[32];
  int idxs[32];
  for (int q = 0; q < 4; q++) {
    _mm256_storeu_ps(vals + q * 8, bv[q]);
    _mm256_storeu_si256((__m256i *)(idxs + q * 8),
                        _mm256_castps_si256(bi[q]));
  }
  return reduce32(vals, idxs);
}

// Unfused: store logits (as matvec would), then argmax_masked_simd
// pass (load logits + bias, same select/reduce). in==NULL synth.
static float *logits_buf;
static int unfused(const float *in, const float *bias) {
  __m256 acc[4], inc[4];
  for (int q = 0; q < 4; q++) {
    acc[q] = _mm256_set1_ps(q * 0.008f);
    inc[q] = _mm256_set1_ps(0.00011f * (1 + (q % 7)));
  }
  for (int rg = 0; rg < GROUPS; rg++)
    for (int q = 0; q < 4; q++) {
      __m256 v;
      if (in) {
        v = _mm256_loadu_ps(in + rg * 32 + q * 8);
      } else {
        acc[q] = _mm256_add_ps(acc[q], inc[q]);
        v = acc[q];
      }
      _mm256_storeu_ps(logits_buf + rg * 32 + q * 8, v);
    }
  return fused(logits_buf, bias, 0, FIRST_MASKED_GROUP);
}

// Scalar oracle: argmax_masked_simd semantics over materialized
// logits+bias (init -1e6/idx0, strict >, smallest-index tie).
static int oracle(const float *in, const float *bias) {
  float bv = -1000000.0f;
  int best = 0;
  for (int i = 0; i < VOCAB; i++) {
    float v = in[i] + bias[i];
    if (v > bv) {
      bv = v;
      best = i;
    }
  }
  return best;
}

static unsigned long long rng_state = 0x9e3779b97f4a7c15ULL;
static float frand(void) {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  unsigned long long x = rng_state * 0x2545f4914f6cdd1dULL;
  return ((x >> 40) / 16777216.0f) * 20.0f - 10.0f;
}

static int exactness(void) {
  float *in = malloc(VOCAB * 4), *bias = malloc(VOCAB * 4);
  int fails = 0, cases = 0;
  // bias: 0 generatable, -1e30 masked (last 293), specials at
  // 151643/151645 generatable (stop/think-like) inside tail.
  for (int trial = 0; trial < 8; trial++) {
    for (int i = 0; i < VOCAB; i++) {
      bias[i] = (i >= 151643 && i != 151643 && i != 151645) ? -1.0e30f : 0.0f;
      in[i] = frand();
    }
    if (trial == 1) { // ties across lanes/groups: max at 5, 37, 151000
      in[5] = in[37] = in[151000] = 99.0f;
    } else if (trial == 2) { // masked global max
      in[151700] = 1.0e6f; in[12345] = 50.0f;
    } else if (trial == 3) { // all below init -1e6
      for (int i = 0; i < VOCAB; i++) in[i] = -2.0e6f - (i % 100);
    } else if (trial == 4) { // max in first group / tail special
      in[3] = 80.0f; in[151645] = 79.0f;
    } else if (trial == 5) { // tail special is global max
      in[151645] = 90.0f; in[3] = 80.0f;
    } else if (trial == 6) { // NaN lane + +/-0 tie at max
      for (int i = 0; i < VOCAB; i++) in[i] = -1.0f;
      in[100] = NAN; in[200] = 0.0f; in[300] = -0.0f;
    } else if (trial == 7) { // all masked-but-one generatable
      for (int i = 0; i < VOCAB; i++) { in[i] = 10.0f; bias[i] = -1.0e30f; }
      bias[77777] = 0.0f; in[77777] = -5.0f;
      // first masked group = 0 here; split must still be exact
    }
    int fmg = (trial == 7) ? 0 : FIRST_MASKED_GROUP;
    int want = oracle(in, bias);
    struct { const char *name; int got; } got[3] = {
        {"cur", fused(in, bias, 0, fmg)},
        {"split", fused(in, bias, 1, fmg)},
        {"unfused", unfused(in, bias)},
    };
    for (int k = 0; k < 3; k++) {
      cases++;
      int ok = got[k].got == want;
      if (!ok) fails++;
      printf("exact trial%d %-7s want=%d got=%d %s\n", trial, got[k].name,
             want, got[k].got, ok ? "PASS" : "FAIL");
    }
  }
  free(in);
  free(bias);
  printf("exactness: %d/%d PASS\n", cases - fails, cases);
  return fails;
}

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); // CPU time: excludes steal/desched under sibling load
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define NV 5
static const char *names[NV] = {"cur", "curAA", "split", "nobias", "unfused"};
static float *bias_bufs[NBUF];
static volatile long sink;

static int run_var(int var, const float *bias) {
  switch (var) {
    case 0: case 1: return fused(NULL, bias, 0, FIRST_MASKED_GROUP);
    case 2: return fused(NULL, bias, 1, FIRST_MASKED_GROUP);
    case 3: return fused(NULL, bias, 2, FIRST_MASKED_GROUP);
    default: return unfused(NULL, bias);
  }
}

int main(void) {
  logits_buf = malloc(VOCAB * 4);
  for (int b = 0; b < NBUF; b++) {
    bias_bufs[b] = malloc(VOCAB * 4);
    for (int i = 0; i < VOCAB; i++)
      bias_bufs[b][i] = (i >= 151643 && i != 151643 && i != 151645)
                            ? -1.0e30f : 0.0f;
  }
  if (exactness()) { printf("EXACTNESS FAIL\n"); return 1; }

  const int ROUNDS = 25, ITERS = 100;
  double us[NV][25];
  for (int r = 0; r < ROUNDS; r++) {
    for (int k = 0; k < NV; k++) {
      int var = (k + r) % NV; // rotate order per round
      double t0 = now_s();
      long s = 0;
      for (int it = 0; it < ITERS; it++)
        s += run_var(var, bias_bufs[(it + r) % NBUF]);
      double dt = now_s() - t0;
      sink += s;
      us[var][r] = dt / ITERS * 1e6;
    }
    printf("round %d us/step:", r);
    for (int v = 0; v < NV; v++) printf(" %s=%.2f", names[v], us[v][r]);
    printf("\n");
    fflush(stdout);
  }
  // medians + paired per-round ratios vs cur
  for (int v = 0; v < NV; v++) {
    double sorted[25], ratio[25];
    memcpy(sorted, us[v], sizeof sorted);
    for (int i = 0; i < ROUNDS; i++)
      for (int j = i + 1; j < ROUNDS; j++)
        if (sorted[j] < sorted[i]) { double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    for (int r = 0; r < ROUNDS; r++) ratio[r] = us[0][r] / us[v][r];
    double rs[25];
    memcpy(rs, ratio, sizeof rs);
    for (int i = 0; i < ROUNDS; i++)
      for (int j = i + 1; j < ROUNDS; j++)
        if (rs[j] < rs[i]) { double t = rs[i]; rs[i] = rs[j]; rs[j] = t; }
    printf("summary %-7s median_us=%.2f paired_vs_cur_median=%.3f "
           "paired_range=[%.3f,%.3f]\n",
           names[v], sorted[ROUNDS / 2], rs[ROUNDS / 2], rs[0],
           rs[ROUNDS - 1]);
  }
  printf("sink=%ld\n", sink);
  return 0;
}
