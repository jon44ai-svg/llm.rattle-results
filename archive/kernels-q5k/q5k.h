/* Q5_K dequant / matvec / dispatch probe (s437). Synthetic blocks only.
 * Format: ggml block_q5_K, 176 B / 256 elem, type id 13.
 *   d f16 @0, dmin f16 @2, scales[12] @4, qh[32] @16, qs[128] @48.
 * No VNNI; AVX2 path is vpmaddubsw + vpmaddwd behind runtime dispatch. */
#ifndef Q5K_H
#define Q5K_H

#include <stdint.h>

#define Q5K_BLOCK_BYTES 176
#define Q5K_QK 256
#define Q5K_TYPE_ID 13 /* GGML_TYPE_Q5_K */

/* Dequantize n_blocks Q5_K blocks into y[n_blocks*256] f32.
 * Op order matches gguf-py: (d*sc)*u - (dmin*mn); build with
 * -ffp-contract=off for bit-identical results. */
void q5k_dequant_row(const uint8_t *blocks, float *y, int n_blocks);

/* Scalar f32 matvec: y[rows] = W[rows x cols] * x[cols],
 * cols a multiple of 256, W packed Q5_K row-major. */
void q5k_matvec_f32(const uint8_t *w, const float *x, float *y,
                    int rows, int cols);

/* Quantize activations to q8 per 256-block: q[i] in [-127,127],
 * d_q8[b] scale, sub_sums[b*8+j] = sum of q over sub-block j.
 * Caller buffers: q[cols], d_q8[cols/256], sub_sums[cols/32]. */
void q5k_quantize_act(const float *x, int8_t *q, float *d_q8,
                      int32_t *sub_sums, int cols);

/* Integer q8 matvec: per block exact S = sum_j sc_j*sum(u*q),
 * M = sum_j mn_j*sum(q); y += d_q8 * (d*S - dmin*M).
 * force_scalar != 0 pins the scalar kernel (paired bench);
 * otherwise runtime dispatch picks AVX2 when available. */
void q5k_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                   const int32_t *sub_sums, float *y, int rows, int cols,
                   int force_scalar);

/* Name of the CPU path runtime dispatch would pick: "avx2" or "scalar". */
const char *q5k_cpu_path(void);

/* Type dispatch for the f32 matvec. Returns 0 on success,
 * -1 for an unsupported ggml type id (only 13 = Q5_K restored here),
 * -2 for a bad shape (cols not a positive multiple of 256). */
int q5k_dispatch_matvec_f32(int type_id, const uint8_t *w, const float *x,
                            float *y, int rows, int cols);

#endif
