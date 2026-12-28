/* Q8_0 dequant / matvec / dispatch probe (s438). Synthetic blocks only.
 * Format: ggml block_q8_0, 34 B / 32 elem, type id 8.
 *   d f16 @0, qs[32] int8 @2. Dequant y_i = d * qs_i.
 * No VNNI; AVX2 path is sign-trick vpmaddubsw + vpmaddwd behind
 * runtime dispatch (ggml vec_dot_q8_0_q8_0 shape). */
#ifndef Q8_H
#define Q8_H

#include <stdint.h>

#define Q8_BLOCK_BYTES 34
#define Q8_QK 32
#define Q8_TYPE_ID 8 /* GGML_TYPE_Q8_0 */

/* Dequantize n_blocks Q8_0 blocks into y[n_blocks*32] f32.
 * One f32 multiply per element; build with -ffp-contract=off for
 * bit-identical results vs gguf-py. */
void q8_dequant_row(const uint8_t *blocks, float *y, int n_blocks);

/* Scalar f32 matvec: y[rows] = W[rows x cols] * x[cols],
 * cols a multiple of 32, W packed Q8_0 row-major. */
void q8_matvec_f32(const uint8_t *w, const float *x, float *y,
                   int rows, int cols);

/* Quantize activations to q8 per 32-block: q[i] in [-127,127],
 * d_q8[b] scale. Caller buffers: q[cols], d_q8[cols/32]. */
void q8_quantize_act(const float *x, int8_t *q, float *d_q8, int cols);

/* Integer q8 matvec: per block exact S = sum(qs_i * q_i),
 * acc += (d_w * d_q8[b]) * S, blocks in order.
 * force_scalar != 0 pins the scalar kernel (paired bench);
 * otherwise runtime dispatch picks AVX2 when available.
 * Both paths share epilogue order: outputs bitwise identical. */
void q8_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_q8,
                  float *y, int rows, int cols, int force_scalar);

/* Name of the CPU path runtime dispatch would pick: "avx2" or "scalar". */
const char *q8_cpu_path(void);

/* Type dispatch for the f32 matvec (the surface an engine calls
 * per-tensor on type_id). Returns 0 on success, -1 for an
 * unsupported ggml type id (only 8 = Q8_0 restored here),
 * -2 for a bad shape (cols not a positive multiple of 32). */
int q8_dispatch_matvec_f32(int type_id, const uint8_t *w, const float *x,
                           float *y, int rows, int cols);

/* Type dispatch for the integer q8 matvec; same return codes. */
int q8_dispatch_matvec_q8(int type_id, const uint8_t *w, const int8_t *q,
                          const float *d_q8, float *y, int rows, int cols,
                          int force_scalar);

#endif
