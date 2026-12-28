// s147 micro: v17 silu-loop + quantize_block (decode) and
// silu-loop + quantize_repack (prefill) vs fused equivalents,
// scalar C translation of engine.rt semantics. memcmp gate.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define FFN 3072
#define BLK (FFN / 256)
#define T 32

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;

static int nearest_int(float f) {
    float v = f + 12582912.0f;
    uint32_t b; memcpy(&b, &v, 4);
    return (int)(b & 0x007fffff) - 0x00400000;
}
static void quantize_block(const float *x, Q8K *out) {
    float max = 0, amax = 0;
    for (int j = 0; j < 256; j++) {
        float ax = x[j] < 0 ? -x[j] : x[j];
        if (ax > amax) { amax = ax; max = x[j]; }
    }
    if (amax == 0) { memset(out, 0, sizeof *out); return; }
    float iscale = -127.0f / max;
    for (int j = 0; j < 256; j++) {
        int v = nearest_int(iscale * x[j]);
        out->qs[j] = v > 127 ? 127 : (int8_t)v;
    }
    for (int b = 0; b < 16; b++) {
        int s = 0;
        for (int i = 0; i < 16; i++) s += out->qs[b * 16 + i];
        out->bsums[b] = (int16_t)s;
    }
    out->d = 1.0f / iscale;
}
static float silu(float g) { return g / (1.0f + expf(-g)); }

// decode v17: silu loop, then quantize_input
static void dec_v17(const float *gate, const float *up, float *act, Q8K *acts) {
    for (int i = 0; i < FFN; i++) act[i] = silu(gate[i]) * up[i];
    for (int b = 0; b < BLK; b++) quantize_block(act + b * 256, &acts[b]);
}
// decode fused (swiglu_quant_fused)
static void dec_fused(const float *gate, const float *up, float *act, Q8K *acts) {
    for (int b = 0; b < BLK; b++) {
        const float *g = gate + b * 256, *u = up + b * 256;
        float *a = act + b * 256, max = 0, amax = 0;
        for (int j = 0; j < 256; j++) {
            a[j] = silu(g[j]) * u[j];
            float ax = a[j] < 0 ? -a[j] : a[j];
            if (ax > amax) { amax = ax; max = a[j]; }
        }
        if (amax == 0) { memset(&acts[b], 0, sizeof(Q8K)); continue; }
        float iscale = -127.0f / max;
        int sum = 0;
        for (int j = 0; j < 256; j++) {
            int v = nearest_int(iscale * a[j]);
            int8_t q = v > 127 ? 127 : (int8_t)v;
            acts[b].qs[j] = q; sum += q;
            if (j % 16 == 15) { acts[b].bsums[j / 16] = (int16_t)sum; sum = 0; }
        }
        acts[b].d = 1.0f / iscale;
    }
}
// prefill ActsT layout
static int8_t qs_t[FFN * T]; static int16_t bs_t[BLK * 16 * T];
static float d_t[BLK * T];
static void pre_v17(const float *gate_c, float *act_c) {
    for (int t = 0; t < T; t++)
        for (int i = 0; i < FFN; i++)
            act_c[t * FFN + i] = silu(gate_c[t * FFN + i]) * act_c[t * FFN + i];
    Q8K tmp;
    for (int t = 0; t < T; t++)
        for (int b = 0; b < BLK; b++) {
            quantize_block(act_c + t * FFN + b * 256, &tmp);
            d_t[b * T + t] = tmp.d;
            for (int j = 0; j < 16; j++) bs_t[(b * 16 + j) * T + t] = tmp.bsums[j];
            for (int i = 0; i < 256; i++) qs_t[(b * 256 + i) * T + t] = tmp.qs[i];
        }
}
static void pre_fused(const float *gate_c, float *act_c) {
    for (int t = 0; t < T; t++)
        for (int b = 0; b < BLK; b++) {
            float *a = act_c + t * FFN + b * 256;
            const float *g = gate_c + t * FFN + b * 256;
            float max = 0, amax = 0;
            for (int j = 0; j < 256; j++) {
                a[j] = silu(g[j]) * a[j];
                float ax = a[j] < 0 ? -a[j] : a[j];
                if (ax > amax) { amax = ax; max = a[j]; }
            }
            if (amax == 0) {
                d_t[b * T + t] = 0;
                for (int j = 0; j < 16; j++) bs_t[(b * 16 + j) * T + t] = 0;
                for (int j = 0; j < 256; j++) qs_t[(b * 256 + j) * T + t] = 0;
                continue;
            }
            float iscale = -127.0f / max;
            d_t[b * T + t] = 1.0f / iscale;
            int sum = 0;
            for (int j = 0; j < 256; j++) {
                int v = nearest_int(iscale * a[j]);
                int8_t q = v > 127 ? 127 : (int8_t)v;
                qs_t[(b * 256 + j) * T + t] = q; sum += q;
                if (j % 16 == 15) {
                    bs_t[(b * 16 + j / 16) * T + t] = (int16_t)sum; sum = 0;
                }
            }
        }
}


// v2: silu loop untouched; 4-acc amax, sign scan, qs+bsums fused
static float amax4(const float *a, float *signed_max) {
    float m0=0,m1=0,m2=0,m3=0;
    for (int j=0;j<256;j+=4) {
        float x0=a[j]<0?-a[j]:a[j], x1=a[j+1]<0?-a[j+1]:a[j+1];
        float x2=a[j+2]<0?-a[j+2]:a[j+2], x3=a[j+3]<0?-a[j+3]:a[j+3];
        if (x0>m0) m0=x0; if (x1>m1) m1=x1;
        if (x2>m2) m2=x2; if (x3>m3) m3=x3;
    }
    float amax=m0; if(m1>amax)amax=m1; if(m2>amax)amax=m2; if(m3>amax)amax=m3;
    *signed_max=0;
    if (amax>0) for (int j=0;j<256;j++) {
        float ax=a[j]<0?-a[j]:a[j];
        if (ax==amax) { *signed_max=a[j]; break; }
    }
    return amax;
}
static void dec_fused2(const float *gate, const float *up, float *act, Q8K *acts) {
    for (int i=0;i<FFN;i++) act[i]=silu(gate[i])*up[i];
    for (int b=0;b<BLK;b++) {
        float *a=act+b*256, max; float amax=amax4(a,&max);
        if (amax==0) { memset(&acts[b],0,sizeof(Q8K)); continue; }
        float iscale=-127.0f/max;
        for (int j=0;j<256;j++) {
            int v=nearest_int(iscale*a[j]);
            acts[b].qs[j]=v>127?127:(int8_t)v;
        }
        for (int bb=0;bb<16;bb++){int sum=0;
            for(int i=0;i<16;i++)sum+=acts[b].qs[bb*16+i];
            acts[b].bsums[bb]=(int16_t)sum;}
        acts[b].d=1.0f/iscale;
    }
}
static void pre_fused2(const float *gate_c, float *act_c) {
    for (int t=0;t<T;t++)
        for (int i=0;i<FFN;i++)
            act_c[t*FFN+i]=silu(gate_c[t*FFN+i])*act_c[t*FFN+i];
    for (int t=0;t<T;t++)
        for (int b=0;b<BLK;b++) {
            float *a=act_c+t*FFN+b*256, max; float amax=amax4(a,&max);
            if (amax==0) {
                d_t[b*T+t]=0;
                for(int j=0;j<16;j++)bs_t[(b*16+j)*T+t]=0;
                for(int j=0;j<256;j++)qs_t[(b*256+j)*T+t]=0;
                continue;
            }
            float iscale=-127.0f/max; d_t[b*T+t]=1.0f/iscale;
            for (int j=0;j<256;j++) {
                int v=nearest_int(iscale*a[j]);
                qs_t[(b*256+j)*T+t]=v>127?127:(int8_t)v;
            }
            for (int bb=0;bb<16;bb++){int sum=0;
                for(int i=0;i<16;i++)sum+=qs_t[(b*256+bb*16+i)*T+t];
                bs_t[(b*16+bb)*T+t]=(int16_t)sum;}
        }
}

static uint64_t rng = 0x12345678abcdefULL;
static float frand(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((rng >> 40) & 0xffffff) / 8388608.0f - 1.0f;
}
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) { qsort(v, n, 8, cmp_d); return v[n / 2]; }

static float gate[FFN], up[FFN], act1[FFN], act2[FFN];
static float gate_c[T * FFN], up_c[T * FFN], ac1[T * FFN], ac2[T * FFN];
static Q8K acts1[BLK], acts2[BLK];

int main(void) {
    for (int i = 0; i < FFN; i++) { gate[i] = frand() * 4; up[i] = frand() * 2; }
    gate[300] = 0; up[301] = 0; // near-zero block content
    for (int i = 0; i < T * FFN; i++) { gate_c[i] = frand() * 4; up_c[i] = frand() * 2; }
    // exactness: decode (incl. all-zero block via up=0 slice)
    dec_v17(gate, up, act1, acts1); dec_fused2(gate, up, act2, acts2);
    int ok = !memcmp(act1, act2, sizeof act1) && !memcmp(acts1, acts2, sizeof acts1);
    memset(up, 0, 256 * sizeof(float));
    dec_v17(gate, up, act1, acts1); dec_fused2(gate, up, act2, acts2);
    ok = ok && !memcmp(acts1, acts2, sizeof acts1);
    printf("decode memcmp %s\n", ok ? "PASS" : "FAIL");
    // exactness: prefill
    memcpy(ac1, up_c, sizeof ac1); pre_v17(gate_c, ac1);
    static int8_t q1[FFN * T]; static int16_t b1[BLK * 16 * T]; static float d1[BLK * T];
    memcpy(q1, qs_t, sizeof q1); memcpy(b1, bs_t, sizeof b1); memcpy(d1, d_t, sizeof d1);
    memcpy(ac2, up_c, sizeof ac2); pre_fused2(gate_c, ac2);
    ok = ok && !memcmp(ac1, ac2, sizeof ac1) && !memcmp(q1, qs_t, sizeof q1)
        && !memcmp(b1, bs_t, sizeof b1) && !memcmp(d1, d_t, sizeof d1);
    printf("prefill memcmp %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;
    for (int i = 0; i < FFN; i++) up[i] = frand() * 2;

    enum { ROUNDS = 31, DEC_REPS = 200, PRE_REPS = 20 };
    double dv[ROUNDS], df[ROUNDS], pv[ROUNDS], pf[ROUNDS], dr[ROUNDS], pr[ROUNDS];
    volatile float sink = 0;
    for (int r = 0; r < ROUNDS; r++) {
        double t0, t1, t2, t3;
        if (r % 2 == 0) {
            t0 = now_ns(); for (int k = 0; k < DEC_REPS; k++) dec_v17(gate, up, act1, acts1);
            t1 = now_ns(); for (int k = 0; k < DEC_REPS; k++) dec_fused2(gate, up, act2, acts2);
            t2 = now_ns();
            memcpy(ac1, up_c, sizeof ac1);
            t2 = now_ns(); for (int k = 0; k < PRE_REPS; k++) { memcpy(ac1, up_c, sizeof ac1); pre_v17(gate_c, ac1); }
            t3 = now_ns(); for (int k = 0; k < PRE_REPS; k++) { memcpy(ac2, up_c, sizeof ac2); pre_fused2(gate_c, ac2); }
            dv[r] = (t1 - t0) / DEC_REPS; df[r] = (t2 - t1) / DEC_REPS;
            pv[r] = (t3 - t2) / PRE_REPS; pf[r] = (now_ns() - t3) / PRE_REPS;
        } else {
            t0 = now_ns(); for (int k = 0; k < DEC_REPS; k++) dec_fused2(gate, up, act2, acts2);
            t1 = now_ns(); for (int k = 0; k < DEC_REPS; k++) dec_v17(gate, up, act1, acts1);
            t2 = now_ns(); for (int k = 0; k < PRE_REPS; k++) { memcpy(ac2, up_c, sizeof ac2); pre_fused2(gate_c, ac2); }
            t3 = now_ns(); for (int k = 0; k < PRE_REPS; k++) { memcpy(ac1, up_c, sizeof ac1); pre_v17(gate_c, ac1); }
            df[r] = (t1 - t0) / DEC_REPS; dv[r] = (t2 - t1) / DEC_REPS;
            pf[r] = (t3 - t2) / PRE_REPS; pv[r] = (now_ns() - t3) / PRE_REPS;
        }
        dr[r] = dv[r] / df[r]; pr[r] = pv[r] / pf[r];
        sink += act1[0] + ac1[0];
    }
    printf("sink=%f\n", sink);
    printf("decode  v17 %.0f ns/layer  fused %.0f ns/layer  paired speedup median %.3f\n",
           median(dv, ROUNDS), median(df, ROUNDS), median(dr, ROUNDS));
    printf("prefill v17 %.0f ns/(T=32 layer)  fused %.0f  paired speedup median %.3f\n",
           median(pv, ROUNDS), median(pf, ROUNDS), median(pr, ROUNDS));
    return 0;
}
