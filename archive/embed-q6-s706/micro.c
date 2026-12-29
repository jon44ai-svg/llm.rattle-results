/* s706 embed Q6_K row dequant micro. Arms:
 *  shipped  = vnni_embed_row (engine-v20-residue TU layout, scalar)
 *  portable = q6k_at replica (engine.rt embed_row fallback form)
 *  contig   = AVX512 widening over a contiguous u8 row cache
 *             (upper bound only: duplicates vocab bytes, RSS-invalid
 *              per s416 which removed the portable copy)
 * Synthetic deterministic Q6 data, rows=8192 cols=1024 (0.6B h),
 * pseudo-random tok order, identity check bitwise across arms. */
#define _GNU_SOURCE
#include "../../engine-v20-residue/vnni_decode.h"
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 8192
#define COLS 1024
#define BLOCKS (COLS / 256)
static uint8_t *U;      /* [ROWS][COLS] u 0..63 */
static uint8_t *SC;     /* [ROWS][BLOCKS][16] int8 bits */
static float *D;        /* [ROWS][BLOCKS] exact f16 values */
static uint8_t *GG;     /* [ROWS][BLOCKS][210] Q6_K blocks */
static VnniMat *M;
static uint64_t rng_state = 706;
static uint32_t rnd(void) {
  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (uint32_t)(rng_state >> 33);
}
static uint16_t f32_to_f16_exact(float f) { /* only for our d values */
  uint32_t x; memcpy(&x, &f, 4);
  return (uint16_t)(((x >> 16) & 0x8000) | (((x >> 23) - 112) << 10) |
                    ((x >> 13) & 0x3ff));
}
static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  int exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
  uint32_t x;
  if (exp == 0) x = sign;
  else x = sign | ((uint32_t)(exp + 112) << 23) | ((uint32_t)frac << 13);
  float f; memcpy(&f, &x, 4); return f;
}
static void setup(void) {
  U = malloc((size_t)ROWS * COLS);
  SC = malloc((size_t)ROWS * BLOCKS * 16);
  D = malloc((size_t)ROWS * BLOCKS * 4);
  GG = calloc((size_t)ROWS * BLOCKS, 210);
  for (size_t i = 0; i < (size_t)ROWS * COLS; i++) U[i] = rnd() & 63;
  for (size_t i = 0; i < (size_t)ROWS * BLOCKS * 16; i++)
    SC[i] = (uint8_t)(int8_t)((int)(rnd() % 31) - 15);
  for (size_t i = 0; i < (size_t)ROWS * BLOCKS; i++)
    D[i] = 0.0078125f * (float)(1 + (rnd() % 8)); /* 2^-7*k, f16-exact */
  for (int r = 0; r < ROWS; r++)
    for (int b = 0; b < BLOCKS; b++) {
      uint8_t *blk = GG + ((size_t)r * BLOCKS + b) * 210;
      for (int i = 0; i < 256; i++) {
        int u = U[((size_t)r * COLS) + b * 256 + i];
        int half = i / 128, lane = i % 32, quad = (i % 128) / 32;
        uint8_t *ql = blk + 64 * half + (quad % 2) * 32 + lane;
        if (quad < 2) *ql |= (uint8_t)(u & 0x0f);
        else *ql |= (uint8_t)((u & 0x0f) << 4);
        blk[128 + 32 * half + lane] |= (uint8_t)(((u >> 4) & 3) << (2 * quad));
      }
      memcpy(blk + 192, SC + ((size_t)r * BLOCKS + b) * 16, 16);
      uint16_t h = f32_to_f16_exact(D[(size_t)r * BLOCKS + b]);
      memcpy(blk + 208, &h, 2);
    }
  M = vnni_mat_create(6, ROWS, COLS, U, SC, NULL, D, NULL);
  if (!M) { fprintf(stderr, "vnni_mat_create failed\n"); exit(2); }
}
static void portable_row(int tok, float *x) { /* q6k_at replica */
  for (int c = 0; c < COLS; c++) {
    int idx = tok * COLS + c, block = idx / 256, i = idx % 256;
    const uint8_t *base = GG + (size_t)block * 210;
    uint16_t h; memcpy(&h, base + 208, 2);
    float d = f16_to_f32(h);
    int half = i / 128, lane = i % 32, quad = (i % 128) / 32;
    int ql0 = base[64 * half + lane], ql1 = base[64 * half + 32 + lane];
    int qh = base[128 + 32 * half + lane];
    int low = quad == 0 ? ql0 & 0x0f : quad == 1 ? ql1 & 0x0f
              : quad == 2 ? ql0 >> 4 : ql1 >> 4;
    int u = low | (((qh >> (2 * quad)) & 3) << 4);
    x[c] = d * (float)(int8_t)base[192 + i / 16] * (float)(u - 32);
  }
}
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void contig_row(int tok, float *x) {
  const uint8_t *u = U + (size_t)tok * COLS;
  for (int b = 0; b < BLOCKS; b++)
    for (int s = 0; s < 16; s++) {
      __m128i bytes = _mm_loadu_si128(
          (const __m128i *)(u + b * 256 + s * 16));
      __m512i v = _mm512_cvtepu8_epi32(bytes);
      v = _mm512_sub_epi32(v, _mm512_set1_epi32(32));
      float ds = D[(size_t)tok * BLOCKS + b] *
                 (float)(int8_t)SC[((size_t)tok * BLOCKS + b) * 16 + s];
      /* shipped order d*sc*(u-32): ds precomputed per 16 = same
       * f32 product, then one mul; bitwise equal. */
      _mm512_storeu_ps(x + b * 256 + s * 16,
                       _mm512_mul_ps(_mm512_cvtepi32_ps(v),
                                     _mm512_set1_ps(ds)));
    }
}
static int check(void) {
  static float a[COLS], b[COLS], c[COLS];
  long bad = 0;
  for (int t = 0; t < ROWS; t += 37) {
    if (vnni_embed_row(M, t, a)) return 2;
    portable_row(t, b); contig_row(t, c);
    for (int i = 0; i < COLS; i++)
      if (memcmp(&a[i], &b[i], 4) || memcmp(&a[i], &c[i], 4)) bad++;
  }
  printf("identity bad=%ld\n", bad);
  return bad != 0;
}
int main(int argc, char **argv) {
  setup();
  if (argc > 1 && !strcmp(argv[1], "check")) return check();
  const char *arm = argc > 1 ? argv[1] : "shipped";
  long iters = argc > 2 ? atol(argv[2]) : 1000000;
  static float x[COLS];
  double sum = 0;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (long i = 0; i < iters; i++) {
    int tok = (int)(((uint64_t)i * 2654435761ULL) >> 19) & (ROWS - 1);
    if (!strcmp(arm, "shipped")) vnni_embed_row(M, tok, x);
    else if (!strcmp(arm, "portable")) portable_row(tok, x);
    else contig_row(tok, x);
    sum += x[(i * 131) & (COLS - 1)];
  }
  clock_gettime(CLOCK_MONOTONIC, &t1);
  double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
  printf("%s rows_per_sec=%.1f ns_per_row=%.1f checksum=%.4f\n",
         arm, iters / sec, sec * 1e9 / iters, sum);
  return 0;
}
