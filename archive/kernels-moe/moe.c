/* Qwen4 MoE expert matvec + top-k routing probe (s113). See moe.h.
 * Dequant layouts/op order mirror ggml + gguf-py and the existing
 * kernels-q5k (s437) / kernels-q8 (s438) / kernels/layout (s35/s36)
 * references. Scalar kernels carry no-tree-vectorize so the bench
 * measures a true scalar path. */
#include "moe.h"

#include <math.h>
#include <string.h>

#define SCALAR __attribute__((optimize("no-tree-vectorize")))

/* Exact f16 -> f32 (all f16 values are exactly representable). */
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static uint16_t load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

/* ggml get_scale_min_k4: 6-bit scale/min for sub-block j (0..7). */
static void scale_min(const uint8_t *packed, int j, int *sc, int *mn) {
    if (j < 4) {
        *sc = packed[j] & 63;
        *mn = packed[j + 4] & 63;
    } else {
        *sc = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
        *mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
    }
}

int moe_type_block(int type_id, int *elems, int *bytes) {
    switch (type_id) {
    case MOE_TYPE_Q8_0: *elems = 32;  *bytes = 34;  return MOE_OK;
    case MOE_TYPE_Q4_K: *elems = 256; *bytes = 144; return MOE_OK;
    case MOE_TYPE_Q5_K: *elems = 256; *bytes = 176; return MOE_OK;
    case MOE_TYPE_Q6_K: *elems = 256; *bytes = 210; return MOE_OK;
    default: return MOE_ERR_TYPE;
    }
}

/* One block -> y[elems]. Caller checked the type id. */
SCALAR static void dequant_block(int type_id, const uint8_t *blk,
                                 float *y) {
    if (type_id == MOE_TYPE_Q8_0) {
        float d = f16_to_f32(load_u16(blk));
        for (int i = 0; i < 32; i++) y[i] = d * (float)(int8_t)blk[2 + i];
        return;
    }
    if (type_id == MOE_TYPE_Q6_K) {
        float d = f16_to_f32(load_u16(blk + 208));
        for (int i = 0; i < 256; i++) {
            int half = i / 128, within = i % 128;
            int lane = within % 32, quadrant = within / 32;
            uint8_t ql = (quadrant % 2 == 0)
                             ? blk[64 * half + lane]
                             : blk[64 * half + 32 + lane];
            int low = (quadrant < 2) ? (ql & 0x0f) : (ql >> 4);
            int high = (blk[128 + 32 * half + lane] >> (2 * quadrant)) & 3;
            int u = low | (high << 4);
            float sc = (float)(int8_t)blk[192 + i / 16];
            y[i] = (d * sc) * (float)(u - 32);
        }
        return;
    }
    /* Q4_K / Q5_K share d, dmin, packed scales. */
    float d = f16_to_f32(load_u16(blk));
    float dmin = f16_to_f32(load_u16(blk + 2));
    for (int j = 0; j < 8; j++) {
        int sc, mn;
        scale_min(blk + 4, j, &sc, &mn);
        float d1 = d * (float)sc;
        float m1 = dmin * (float)mn;
        for (int lane = 0; lane < 32; lane++) {
            int i = 32 * j + lane;
            int u;
            if (type_id == MOE_TYPE_Q4_K) {
                int chunk = i / 64, within = i % 64;
                uint8_t byte = blk[16 + 32 * chunk + within % 32];
                u = (within < 32) ? (byte & 0x0f) : (byte >> 4);
            } else { /* Q5_K */
                uint8_t byte = blk[48 + 32 * (j / 2) + lane];
                int low = (j % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
                int high = (blk[16 + lane] >> j) & 1;
                u = low | (high << 4);
            }
            y[i] = d1 * (float)u - m1;
        }
    }
}

int moe_dequant_row(int type_id, const uint8_t *blocks, float *y,
                    int n_blocks) {
    int elems, bytes;
    int rc = moe_type_block(type_id, &elems, &bytes);
    if (rc != MOE_OK) return rc;
    if (n_blocks < 0) return MOE_ERR_SHAPE;
    for (int b = 0; b < n_blocks; b++)
        dequant_block(type_id, blocks + (size_t)b * bytes,
                      y + (size_t)b * elems);
    return MOE_OK;
}

SCALAR int moe_matvec(const MoeTensor *w, const float *x, float *y) {
    int elems, bytes;
    int rc = moe_type_block(w->type_id, &elems, &bytes);
    if (rc != MOE_OK) return rc;
    if (w->rows < 1 || w->cols < 1 || w->cols % elems != 0)
        return MOE_ERR_SHAPE;
    int per_row = w->cols / elems;
    float tmp[256];
    for (int r = 0; r < w->rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            dequant_block(w->type_id,
                          w->data + ((size_t)r * per_row + b) * bytes,
                          tmp);
            const float *xb = x + b * elems;
            for (int i = 0; i < elems; i++) acc += tmp[i] * xb[i];
        }
        y[r] = acc;
    }
    return MOE_OK;
}

float moe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

SCALAR int moe_route(const float *logits, int n_experts, int k,
                     float *probs, int *ids, float *weights) {
    if (n_experts < 1 || k < 1 || k > n_experts) return MOE_ERR_ROUTE;
    /* Softmax is monotonic and renormalised top-k weights satisfy
     * p_i / sum_sel(p) = exp(l_i) / sum_sel(exp(l_j)), so select
     * on raw logits and exponentiate only the k selected. (First
     * version softmaxed all E logits: 11.7 us/token at E=256 k=8
     * [VM t1], expf-bound; see README Results.) probs is scratch
     * kept for API stability; only probs[0..k] is used. */
    (void)probs;
    int filled = 0;
    for (int i = 0; i < n_experts; i++) {
        float v = logits[i];
        if (filled == k && v <= logits[ids[k - 1]]) continue;
        int pos = (filled < k) ? filled : k - 1;
        while (pos > 0 && logits[ids[pos - 1]] < v) {
            ids[pos] = ids[pos - 1];
            pos--;
        }
        ids[pos] = i;
        if (filled < k) filled++;
    }
    /* ids descending by logit; equal logits keep the lower id
     * first because insertion shifts only on strict <. */
    float mx = logits[ids[0]];
    float wsum = 0.0f;
    for (int t = 0; t < k; t++) {
        weights[t] = expf(logits[ids[t]] - mx);
        wsum += weights[t];
    }
    for (int t = 0; t < k; t++) weights[t] /= wsum;
    return MOE_OK;
}

static int check_tensor(const MoeTensor *w, int rows, int cols) {
    int elems, bytes;
    int rc = moe_type_block(w->type_id, &elems, &bytes);
    if (rc != MOE_OK) return rc;
    if (w->rows != rows || w->cols != cols) return MOE_ERR_DIM;
    if (cols < 1 || cols % elems != 0) return MOE_ERR_SHAPE;
    return MOE_OK;
}

int moe_expert_forward(const MoeExpert *e, const float *x, int hidden,
                       int inter, float *gate, float *up, float *act,
                       float *y) {
    int rc;
    if ((rc = check_tensor(&e->gate, inter, hidden)) != MOE_OK) return rc;
    if ((rc = check_tensor(&e->up, inter, hidden)) != MOE_OK) return rc;
    if ((rc = check_tensor(&e->down, hidden, inter)) != MOE_OK) return rc;
    if ((rc = moe_matvec(&e->gate, x, gate)) != MOE_OK) return rc;
    if ((rc = moe_matvec(&e->up, x, up)) != MOE_OK) return rc;
    for (int i = 0; i < inter; i++)
        act[i] = (gate[i] * moe_sigmoid(gate[i])) * up[i];
    return moe_matvec(&e->down, act, y);
}

int moe_forward(const float *x, int hidden, int inter,
                const float *logits, int n_experts, int k,
                const MoeExpert *experts, const MoeExpert *shared,
                float shared_logit, int dense, MoeWorkspace *ws,
                float *y) {
    int rc = moe_route(logits, n_experts, k, ws->probs, ws->ids,
                       ws->weights);
    if (rc != MOE_OK) return rc;
    /* Accumulate in ascending expert-id order in both modes so
     * routed and dense outputs match exactly. */
    for (int a = 1; a < k; a++) {
        int id = ws->ids[a];
        float w = ws->weights[a];
        int b = a - 1;
        while (b >= 0 && ws->ids[b] > id) {
            ws->ids[b + 1] = ws->ids[b];
            ws->weights[b + 1] = ws->weights[b];
            b--;
        }
        ws->ids[b + 1] = id;
        ws->weights[b + 1] = w;
    }
    for (int i = 0; i < hidden; i++) y[i] = 0.0f;
    int n_run = dense ? n_experts : k;
    for (int t = 0; t < n_run; t++) {
        int id = dense ? t : ws->ids[t];
        float w = 0.0f;
        if (dense) {
            for (int s = 0; s < k; s++)
                if (ws->ids[s] == id) w = ws->weights[s];
        } else {
            w = ws->weights[t];
        }
        rc = moe_expert_forward(&experts[id], x, hidden, inter,
                                ws->gate, ws->up, ws->act,
                                ws->expert_out);
        if (rc != MOE_OK) return rc;
        for (int i = 0; i < hidden; i++) y[i] += w * ws->expert_out[i];
    }
    if (shared != NULL) {
        rc = moe_expert_forward(shared, x, hidden, inter, ws->gate,
                                ws->up, ws->act, ws->expert_out);
        if (rc != MOE_OK) return rc;
        float g = moe_sigmoid(shared_logit);
        for (int i = 0; i < hidden; i++) y[i] += g * ws->expert_out[i];
    }
    return MOE_OK;
}
