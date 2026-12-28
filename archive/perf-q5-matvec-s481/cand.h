/* Q5_K matvec engine candidate (s481). See README.md.
 * Same signature/semantics as s437 q5k_matvec_q8; row-interleave
 * width R in {1,2,4} (other values fall back to 1). Output is
 * bit-identical to q5k_matvec_q8: exact integer S/M, identical
 * f32 epilogue per (row, block). No VNNI. */
#ifndef CAND_H
#define CAND_H

#include <stdint.h>

void q5k_matvec_cand(const uint8_t *w, const int8_t *q, const float *d_q8,
                     const int32_t *sub_sums, float *y, int rows, int cols,
                     int row_width);

#endif
