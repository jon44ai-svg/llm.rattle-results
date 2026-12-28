/* Qwen4 MoE expert matvec + top-k routing probe (s113).
 * Synthetic blocks only; no model download. Routing: softmax ->
 * top-k (ties to lower expert id) -> renormalise, plus shared
 * expert scaled by sigmoid(shared_logit). Expert FFN is SwiGLU.
 * Per-tensor dispatch on ggml type id: 8 Q8_0, 12 Q4_K, 13 Q5_K,
 * 14 Q6_K. Scalar f32 dequant-on-the-fly; no VNNI. */
#ifndef MOE_H
#define MOE_H

#include <stdint.h>

#define MOE_TYPE_Q8_0 8
#define MOE_TYPE_Q4_K 12
#define MOE_TYPE_Q5_K 13
#define MOE_TYPE_Q6_K 14

#define MOE_OK 0
#define MOE_ERR_TYPE (-1)  /* unsupported ggml type id */
#define MOE_ERR_SHAPE (-2) /* cols not a positive multiple of block size */
#define MOE_ERR_ROUTE (-3) /* E<1, k<1 or k>E */
#define MOE_ERR_DIM (-4)   /* tensor dims do not match hidden/inter */

typedef struct {
    int type_id;
    const uint8_t *data; /* packed blocks, row-major */
    int rows;
    int cols;
} MoeTensor;

typedef struct {
    MoeTensor gate; /* inter x hidden */
    MoeTensor up;   /* inter x hidden */
    MoeTensor down; /* hidden x inter */
} MoeExpert;

/* Caller-owned scratch, sized once for (E, k, hidden, inter). */
typedef struct {
    float *probs;      /* E */
    int *ids;          /* k */
    float *weights;    /* k */
    float *gate;       /* inter */
    float *up;         /* inter */
    float *act;        /* inter */
    float *expert_out; /* hidden */
} MoeWorkspace;

/* Block geometry for a type id. MOE_OK or MOE_ERR_TYPE. */
int moe_type_block(int type_id, int *elems, int *bytes);

/* Dequantize n_blocks packed blocks into y[n_blocks*elems] f32.
 * Op order matches gguf-py; build -ffp-contract=off for
 * bit-identical results. */
int moe_dequant_row(int type_id, const uint8_t *blocks, float *y,
                    int n_blocks);

/* y[rows] = W[rows x cols] * x[cols], dispatched on w->type_id. */
int moe_matvec(const MoeTensor *w, const float *x, float *y);

/* Stable softmax + top-k + renormalise. ids/weights come back in
 * descending probability order; ties resolve to the lower expert
 * id. probs is caller scratch of size E. */
int moe_route(const float *logits, int n_experts, int k, float *probs,
              int *ids, float *weights);

float moe_sigmoid(float x);

/* One expert: y[hidden] = down(silu(gate(x)) * up(x)).
 * gate/up/act are caller scratch of size inter. */
int moe_expert_forward(const MoeExpert *e, const float *x, int hidden,
                       int inter, float *gate, float *up, float *act,
                       float *y);

/* Full MoE token: route, weighted sum of selected experts in
 * ascending expert-id order, plus sigmoid(shared_logit)*shared(x)
 * when shared != NULL. dense != 0 computes every expert and
 * weights unselected ones by exactly 0 (bench baseline; same
 * accumulation order, so outputs match routed exactly). */
int moe_forward(const float *x, int hidden, int inter,
                const float *logits, int n_experts, int k,
                const MoeExpert *experts, const MoeExpert *shared,
                float shared_logit, int dense, MoeWorkspace *ws,
                float *y);

#endif
