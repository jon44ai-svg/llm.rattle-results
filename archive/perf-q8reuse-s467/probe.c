// s467 probe: quantize_repack variants, exact vs shipped-form A.
// A shipped (tmp+scalar strided scatter) B scatter-only C quant-only
// D tiled transpose (32 toks) E direct strided quantize F A-no-bsums
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;
typedef struct { int8_t *qs; int16_t *bsums; float *d; } ActsT;

static int nearest_int(float f) {
    float v = f + 12582912.0f; uint32_t b; memcpy(&b, &v, 4);
    return (int)(b & 0x007fffff) - 0x00400000;
}
// scalar semantics = engine quantize_block_scalar (guards omitted:
// probe inputs finite by construction; noted in README)
static void quant_block(const float *x, Q8K *out, int bsums) {
    float max = 0, amax = 0;
    for (int j = 0; j < 256; j++) {
        float ax = fabsf(x[j]);
        if (ax > amax) { amax = ax; max = x[j]; }
    }
    if (amax == 0) { memset(out, 0, sizeof *out); return; }
    float iscale = -127.0f / max;
    for (int j = 0; j < 256; j++) {
        int v = nearest_int(iscale * x[j]);
        out->qs[j] = v > 127 ? 127 : (int8_t)v;
    }
    if (bsums) for (int b = 0; b < 16; b++) {
        int s = 0; for (int i = 0; i < 16; i++) s += out->qs[b*16+i];
        out->bsums[b] = (int16_t)s;
    }
    out->d = 1.0f / iscale;
}
static void scatter(const Q8K *tmp, int b, int t, int T, ActsT *at, int bsums) {
    at->d[b*T+t] = tmp->d;
    if (bsums) for (int j = 0; j < 16; j++) at->bsums[(b*16+j)*T+t] = tmp->bsums[j];
    for (int i = 0; i < 256; i++) at->qs[(b*256+i)*T+t] = tmp->qs[i];
}
static void varA(const float *x, int n, int T, int cols, ActsT *at, int bsums) {
    int blocks = cols/256; Q8K tmp;
    for (int t = 0; t < T; t++) for (int b = 0; b < blocks; b++) {
        if (t < n) quant_block(&x[t*cols+b*256], &tmp, bsums);
        else memset(&tmp, 0, sizeof tmp);
        scatter(&tmp, b, t, T, at, bsums);
    }
}
static void varB(const Q8K *pre, int n, int T, int cols, ActsT *at) {
    int blocks = cols/256; Q8K zero; memset(&zero,0,sizeof zero);
    for (int t = 0; t < T; t++) for (int b = 0; b < blocks; b++)
        scatter(t < n ? &pre[t*blocks+b] : &zero, b, t, T, at, 1);
}
static double varC(const float *x, int n, int cols) {
    int blocks = cols/256; Q8K tmp; double s = 0;
    for (int t = 0; t < n; t++) for (int b = 0; b < blocks; b++) {
        quant_block(&x[t*cols+b*256], &tmp, 1); s += tmp.d + tmp.qs[7];
    }
    return s;
}
static void varD(const float *x, int n, int T, int cols, ActsT *at) {
    int blocks = cols/256; static Q8K tmp32[32];
    for (int b = 0; b < blocks; b++)
        for (int t0 = 0; t0 < T; t0 += 32) {
            for (int t = 0; t < 32; t++) {
                if (t0+t < n) quant_block(&x[(t0+t)*cols+b*256], &tmp32[t], 1);
                else memset(&tmp32[t], 0, sizeof(Q8K));
            }
            for (int t = 0; t < 32; t++) {
                at->d[b*T+t0+t] = tmp32[t].d;
                for (int j = 0; j < 16; j++) at->bsums[(b*16+j)*T+t0+t] = tmp32[t].bsums[j];
            }
            for (int i = 0; i < 256; i++) {
                int8_t *dst = &at->qs[(b*256+i)*T+t0];
                for (int t = 0; t < 32; t++) dst[t] = tmp32[t].qs[i];
            }
        }
}
static void varE(const float *x, int n, int T, int cols, ActsT *at) {
    int blocks = cols/256;
    for (int t = 0; t < T; t++) for (int b = 0; b < blocks; b++) {
        if (t >= n) { Q8K z; memset(&z,0,sizeof z); scatter(&z,b,t,T,at,1); continue; }
        const float *xb = &x[t*cols+b*256];
        float max = 0, amax = 0;
        for (int j = 0; j < 256; j++) { float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
        if (amax == 0) { Q8K z; memset(&z,0,sizeof z); scatter(&z,b,t,T,at,1); continue; }
        float iscale = -127.0f / max; int bs[16] = {0};
        for (int j = 0; j < 256; j++) {
            int v = nearest_int(iscale * xb[j]); if (v > 127) v = 127;
            at->qs[(b*256+j)*T+t] = (int8_t)v; bs[j/16] += v;
        }
        for (int j = 0; j < 16; j++) at->bsums[(b*16+j)*T+t] = (int16_t)bs[j];
        at->d[b*T+t] = 1.0f / iscale;
    }
}
static double now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec*1e9 + ts.tv_nsec; }
static int cmp_d(const void *a, const void *b) { double x=*(double*)a, y=*(double*)b;
    return x<y?-1:x>y?1:0; }
static double med(double *v, int n) { qsort(v,n,8,cmp_d); return v[n/2]; }

int main(void) {
    // deterministic input, max cols/T
    int COLS = 3072, TMAX = 128;
    float *x = malloc((size_t)TMAX*COLS*4);
    uint32_t s = 12345;
    for (size_t i = 0; i < (size_t)TMAX*COLS; i++) {
        s = s*1664525u + 1013904223u;
        x[i] = ((s>>8) & 0xffff)/32768.0f - 1.0f; // [-1,1)
        if (i % 4093 == 0) x[i] = 0; if (i % 8191 == 0) x[i] = -2.5f;
    }
    struct { int cols, T, n; } shapes[] = {{3072,128,128},{1024,128,128},{3072,32,32},{3072,128,96}};
    const char *names[] = {"A","B","C","D","E","F","A2"};
    for (int sh = 0; sh < 4; sh++) {
        int cols = shapes[sh].cols, T = shapes[sh].T, n = shapes[sh].n, blocks = cols/256;
        ActsT at[7];
        for (int v = 0; v < 7; v++) {
            at[v].qs = malloc((size_t)cols*T); at[v].bsums = malloc((size_t)blocks*16*T*2);
            at[v].d = malloc((size_t)blocks*T*4);
            memset(at[v].qs, 0x5a, (size_t)cols*T); memset(at[v].bsums, 0x5a, (size_t)blocks*16*T*2);
            memset(at[v].d, 0x5a, (size_t)blocks*T*4);
        }
        Q8K *pre = malloc((size_t)T*blocks*sizeof(Q8K));
        for (int t = 0; t < T; t++) for (int b = 0; b < blocks; b++)
            quant_block(&x[t*cols+b*256], &pre[t*blocks+b], 1);
        // exactness (once)
        varA(x,n,T,cols,&at[0],1); varB(pre,n,T,cols,&at[1]);
        varD(x,n,T,cols,&at[3]); varE(x,n,T,cols,&at[4]); varA(x,n,T,cols,&at[5],0);
        int exact = !memcmp(at[0].qs,at[1].qs,cols*T) && !memcmp(at[0].qs,at[3].qs,cols*T)
            && !memcmp(at[0].qs,at[4].qs,cols*T) && !memcmp(at[0].qs,at[5].qs,cols*T)
            && !memcmp(at[0].bsums,at[1].bsums,blocks*16*T*2)
            && !memcmp(at[0].bsums,at[3].bsums,blocks*16*T*2)
            && !memcmp(at[0].bsums,at[4].bsums,blocks*16*T*2)
            && !memcmp(at[0].d,at[3].d,blocks*T*4) && !memcmp(at[0].d,at[5].d,blocks*T*4);
        printf("shape cols=%d T=%d n=%d exact_BDE_Fqs_d=%d\n", cols, T, n, exact);
        if (!exact) return 1;
        int ROUNDS = 41, REPS = cols==3072&&T==128 ? 5 : 10;
        double t[7][41], ratio[7][41]; double sink = 0;
        for (int r = 0; r < ROUNDS; r++) {
            for (int k = 0; k < 7; k++) {
                int v = (k + r) % 7; double t0 = now_ns();
                for (int rep = 0; rep < REPS; rep++) {
                    switch (v) {
                    case 0: varA(x,n,T,cols,&at[0],1); break;
                    case 1: varB(pre,n,T,cols,&at[1]); break;
                    case 2: sink += varC(x,n,cols); break;
                    case 3: varD(x,n,T,cols,&at[3]); break;
                    case 4: varE(x,n,T,cols,&at[4]); break;
                    case 5: varA(x,n,T,cols,&at[5],0); break;
                    case 6: varA(x,n,T,cols,&at[6],1); break;
                    }
                }
                t[v][r] = (now_ns()-t0)/REPS;
            }
            for (int v = 0; v < 7; v++) ratio[v][r] = t[v][r]/t[0][r];
        }
        double amin = 1e30; for (int r = 0; r < ROUNDS; r++) if (t[0][r] < amin) amin = t[0][r];
        for (int v = 0; v < 7; v++) {
            double tt[41], rr[41]; memcpy(tt,t[v],sizeof tt); memcpy(rr,ratio[v],sizeof rr);
            double mt = med(tt,ROUNDS), mr = med(rr,ROUNDS);
            printf("  %s median_ns=%.0f min_ns=%.0f min_ns_per_block=%.1f min_vs_A=%.4f paired_vs_A=%.4f [q1 %.4f q3 %.4f]\n",
                names[v], mt, tt[0], tt[0]/(n*blocks), tt[0]/amin, mr, rr[ROUNDS/4], rr[3*ROUNDS/4]);
        }
        printf("  sink=%.3f checksum_qs=%d\n", sink, at[0].qs[cols*T/2]);
        for (int v = 0; v < 7; v++) { free(at[v].qs); free(at[v].bsums); free(at[v].d); }
        free(pre);
    }
    return 0;
}
