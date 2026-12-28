/* Q5_K prefill matmat (s439): token-tile q8 matmat over the s437
 * kernels-q5k base. Synthetic probe only; no engine integration.
 * Layouts: W packed Q5_K [rows][cols/256 blocks];
 * q [T][cols] i8, d_q8 [T][cols/256], sub_sums [T][cols/32]
 * (from q5k_quantize_act per token); y [T][rows] f32.
 * Output is bit-identical to T repetitions of q5k_matvec_q8:
 * exact integer S/M, identical f32 epilogue order per (token,row).
 * tile in {1,4,8,16}; other values fall back to tile 1.
 * No VNNI: AVX2 vpmaddubsw + vpmaddwd + vpmulld only. */
#ifndef Q5K_MATMAT_H
#define Q5K_MATMAT_H

#include <stdint.h>

void q5k_matmat_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                   const int32_t *sub_sums, float *y, int rows, int cols,
                   int tokens, int tile);

#endif
