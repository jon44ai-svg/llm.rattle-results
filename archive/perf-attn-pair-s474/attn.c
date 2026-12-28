// s474 decode attn pair fuse ctx sweep, exact. Mirrors shipped
// engine-v19-kvauto attn_decode_pair / per-head fallback form:
// nq16 nkv8 d128, 4-acc 16-lane dot, scalar softmax, 8-acc V,
// no FMA. Arms: perhead, pairshare, pairfused (shipped), AA.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 128
#define NQ 16
#define NKV 8
#define MAXCTX 8192
static const float SCALE = 0.08838834764831845f; // 1/sqrt(128)

typedef __m512 v16;
static inline v16 v16_add(v16 a, v16 b) { return _mm512_add_ps(a,b); }
static inline v16 v16_mul(v16 a, v16 b) { return _mm512_mul_ps(a,b); }
static inline v16 v16_splat(float x) { return _mm512_set1_ps(x); }
static inline v16 v16_zero(void) { return _mm512_setzero_ps(); }
static inline float v16_reduce(v16 a) { return _mm512_reduce_add_ps(a); }
static inline v16 load16_f32(const float *p) { return _mm512_loadu_ps(p); }
static inline v16 load16_f16(const uint16_t *p) {
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));
}
static inline void store16(float *p, v16 a) { _mm512_storeu_ps(p,a); }

// Generate perhead + pair for a dtype. ELEM float/uint16_t, LOAD fn.
#define GEN(SUFFIX, ELEM, LOAD) \
static void perhead_##SUFFIX(const float *q, const ELEM *K, const ELEM *V, \
    float *attn, int ctx, float *scores, float *probs) { \
  for (int j=0;j<NQ;j++) { \
    const ELEM *kb0 = K + (size_t)(j/2)*ctx*D; \
    const ELEM *vb0 = V + (size_t)(j/2)*ctx*D; \
    v16 qv[8]; for(int c=0;c<8;c++) qv[c]=load16_f32(q+j*D+c*16); \
    float mx=-1000000.0f; \
    for (int s=0;s<ctx;s++) { \
      const ELEM *kb=kb0+(size_t)s*D; \
      v16 a0=v16_zero(),a1=v16_zero(),a2=v16_zero(),a3=v16_zero(); \
      a0=v16_add(a0,v16_mul(LOAD(kb),qv[0])); \
      a0=v16_add(a0,v16_mul(LOAD(kb+16),qv[1])); \
      a1=v16_add(a1,v16_mul(LOAD(kb+32),qv[2])); \
      a1=v16_add(a1,v16_mul(LOAD(kb+48),qv[3])); \
      a2=v16_add(a2,v16_mul(LOAD(kb+64),qv[4])); \
      a2=v16_add(a2,v16_mul(LOAD(kb+80),qv[5])); \
      a3=v16_add(a3,v16_mul(LOAD(kb+96),qv[6])); \
      a3=v16_add(a3,v16_mul(LOAD(kb+112),qv[7])); \
      scores[s]=v16_reduce(v16_add(v16_add(a0,a1),v16_add(a2,a3)))*SCALE; \
      if (scores[s]>mx) mx=scores[s]; \
    } \
    float denom=0.0f; \
    for (int s=0;s<ctx;s++){ probs[s]=expf(scores[s]-mx); denom+=probs[s]; } \
    for (int s=0;s<ctx;s++) probs[s]=probs[s]/denom; \
    v16 o[8]; for(int c=0;c<8;c++) o[c]=v16_zero(); \
    for (int s=0;s<ctx;s++) { \
      const ELEM *vb=vb0+(size_t)s*D; v16 p=v16_splat(probs[s]); \
      for(int c=0;c<8;c++) o[c]=v16_add(o[c],v16_mul(LOAD(vb+c*16),p)); \
    } \
    for(int c=0;c<8;c++) store16(attn+j*D+c*16,o[c]); \
  } \
} \
static void pair_##SUFFIX(const float *q, const ELEM *K, const ELEM *V, \
    float *attn, int ctx, float *scores, float *probs, \
    float *scores_b, float *probs_b, int fused) { \
  for (int kv=0;kv<NKV;kv++) { \
    const ELEM *kb0=K+(size_t)kv*ctx*D; \
    const ELEM *vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; \
    v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){ qv[c]=load16_f32(q+qb+c*16); rv[c]=load16_f32(q+rb+c*16);} \
    float mx=-1000000.0f, mx_b=-1000000.0f; \
    for (int s=0;s<ctx;s++) { \
      const ELEM *kb=kb0+(size_t)s*D; \
      v16 a0=v16_zero(),a1=v16_zero(),a2=v16_zero(),a3=v16_zero(); \
      v16 b0=v16_zero(),b1=v16_zero(),b2=v16_zero(),b3=v16_zero(); \
      v16 k; \
      k=LOAD(kb);     a0=v16_add(a0,v16_mul(k,qv[0])); b0=v16_add(b0,v16_mul(k,rv[0])); \
      k=LOAD(kb+16);  a0=v16_add(a0,v16_mul(k,qv[1])); b0=v16_add(b0,v16_mul(k,rv[1])); \
      k=LOAD(kb+32);  a1=v16_add(a1,v16_mul(k,qv[2])); b1=v16_add(b1,v16_mul(k,rv[2])); \
      k=LOAD(kb+48);  a1=v16_add(a1,v16_mul(k,qv[3])); b1=v16_add(b1,v16_mul(k,rv[3])); \
      k=LOAD(kb+64);  a2=v16_add(a2,v16_mul(k,qv[4])); b2=v16_add(b2,v16_mul(k,rv[4])); \
      k=LOAD(kb+80);  a2=v16_add(a2,v16_mul(k,qv[5])); b2=v16_add(b2,v16_mul(k,rv[5])); \
      k=LOAD(kb+96);  a3=v16_add(a3,v16_mul(k,qv[6])); b3=v16_add(b3,v16_mul(k,rv[6])); \
      k=LOAD(kb+112); a3=v16_add(a3,v16_mul(k,qv[7])); b3=v16_add(b3,v16_mul(k,rv[7])); \
      scores[s]=v16_reduce(v16_add(v16_add(a0,a1),v16_add(a2,a3)))*SCALE; \
      scores_b[s]=v16_reduce(v16_add(v16_add(b0,b1),v16_add(b2,b3)))*SCALE; \
      if (scores[s]>mx) mx=scores[s]; \
      if (scores_b[s]>mx_b) mx_b=scores_b[s]; \
    } \
    float denom=0.0f, denom_b=0.0f; \
    for (int s=0;s<ctx;s++){ \
      probs[s]=expf(scores[s]-mx); denom+=probs[s]; \
      probs_b[s]=expf(scores_b[s]-mx_b); denom_b+=probs_b[s]; \
    } \
    if (!fused) for (int s=0;s<ctx;s++){ probs[s]/=denom; probs_b[s]/=denom_b; } \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=v16_zero();w[c]=v16_zero();} \
    for (int s=0;s<ctx;s++) { \
      const ELEM *vb=vb0+(size_t)s*D; \
      v16 pa=v16_splat(fused?probs[s]/denom:probs[s]); \
      v16 pb=v16_splat(fused?probs_b[s]/denom_b:probs_b[s]); \
      for(int c=0;c<8;c++){ v16 v=LOAD(vb+c*16); \
        o[c]=v16_add(o[c],v16_mul(v,pa)); w[c]=v16_add(w[c],v16_mul(v,pb)); } \
    } \
    for(int c=0;c<8;c++){ store16(attn+qb+c*16,o[c]); store16(attn+rb+c*16,w[c]); } \
  } \
}
GEN(f32, float, load16_f32)
GEN(f16, uint16_t, load16_f16)

// scalar_dot (--attn w) exactness forms, f32
static void perhead_scalar(const float *q,const float *K,const float *V,
    float *attn,int ctx,float *scores,float *probs){
  for(int j=0;j<NQ;j++){
    const float *kb0=K+(size_t)(j/2)*ctx*D, *vb0=V+(size_t)(j/2)*ctx*D;
    float mx=-1000000.0f;
    for(int s=0;s<ctx;s++){ float dot=0.0f;
      for(int i=0;i<D;i++) dot+=q[j*D+i]*kb0[(size_t)s*D+i];
      scores[s]=dot*SCALE; if(scores[s]>mx)mx=scores[s]; }
    float denom=0.0f;
    for(int s=0;s<ctx;s++){probs[s]=expf(scores[s]-mx);denom+=probs[s];}
    for(int s=0;s<ctx;s++) probs[s]/=denom;
    v16 o[8]; for(int c=0;c<8;c++)o[c]=v16_zero();
    for(int s=0;s<ctx;s++){ v16 p=v16_splat(probs[s]);
      for(int c=0;c<8;c++)o[c]=v16_add(o[c],v16_mul(load16_f32(vb0+(size_t)s*D+c*16),p)); }
    for(int c=0;c<8;c++)store16(attn+j*D+c*16,o[c]);
  }
}
static void pair_scalar(const float *q,const float *K,const float *V,
    float *attn,int ctx,float *scores,float *probs,float *scores_b,float *probs_b){
  for(int kv=0;kv<NKV;kv++){
    const float *kb0=K+(size_t)kv*ctx*D, *vb0=V+(size_t)kv*ctx*D;
    int qb=(2*kv)*D, rb=qb+D;
    float mx=-1000000.0f,mx_b=-1000000.0f;
    for(int s=0;s<ctx;s++){ float dot=0.0f,dot_b=0.0f;
      for(int i=0;i<D;i++){ float kval=kb0[(size_t)s*D+i];
        dot+=q[qb+i]*kval; dot_b+=q[rb+i]*kval; }
      scores[s]=dot*SCALE; scores_b[s]=dot_b*SCALE;
      if(scores[s]>mx)mx=scores[s]; if(scores_b[s]>mx_b)mx_b=scores_b[s]; }
    float denom=0.0f,denom_b=0.0f;
    for(int s=0;s<ctx;s++){probs[s]=expf(scores[s]-mx);denom+=probs[s];
      probs_b[s]=expf(scores_b[s]-mx_b);denom_b+=probs_b[s];}
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=v16_zero();w[c]=v16_zero();}
    for(int s=0;s<ctx;s++){
      v16 pa=v16_splat(probs[s]/denom), pb=v16_splat(probs_b[s]/denom_b);
      for(int c=0;c<8;c++){ v16 v=load16_f32(vb0+(size_t)s*D+c*16);
        o[c]=v16_add(o[c],v16_mul(v,pa)); w[c]=v16_add(w[c],v16_mul(v,pb)); } }
    for(int c=0;c<8;c++){store16(attn+qb+c*16,o[c]);store16(attn+rb+c*16,w[c]);}
  }
}

static uint64_t rng_state=0x9e3779b97f4a7c15ULL;
static float frand(float lo,float hi){
  rng_state^=rng_state<<13; rng_state^=rng_state>>7; rng_state^=rng_state<<17;
  double u=(rng_state>>11)*(1.0/9007199254740992.0);
  return (float)(lo+(hi-lo)*u);
}
static double now_cpu(void){
  struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
  return ts.tv_sec+ts.tv_nsec*1e-9;
}
static int cmpd(const void*a,const void*b){
  double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y);
}
static double median(double *v,int n){
  double *c=malloc(n*sizeof(double)); memcpy(c,v,n*sizeof(double));
  qsort(c,n,sizeof(double),cmpd);
  double m=n%2?c[n/2]:0.5*(c[n/2-1]+c[n/2]); free(c); return m;
}
static double dmin(double*v,int n){double m=v[0];for(int i=1;i<n;i++)if(v[i]<m)m=v[i];return m;}
static double dmax(double*v,int n){double m=v[0];for(int i=1;i<n;i++)if(v[i]>m)m=v[i];return m;}

static float scores[MAXCTX],probs[MAXCTX],scores_b[MAXCTX],probs_b[MAXCTX];
static float qbuf[NQ*D], attn_ref[NQ*D], attn_out[NQ*D];
static double sink=0;
static int exact_fail=0;

static void check_exact(const char*label,int ok){
  printf("EXACT %-28s %s\n",label,ok?"PASS":"FAIL");
  if(!ok) exact_fail++;
}

// fill one buffer; mode 0 normal, 1 adversarial (big scores/V, paired heads equal q)
static void fill(int is16,int ctx,void*K,void*V,int mode){
  size_t n=(size_t)NKV*ctx*D;
  float ks = mode?6.0f:1.5f, vs = mode?40.0f:0.5f;
  for(size_t i=0;i<n;i++){
    float k=frand(-ks,ks), v=frand(-vs,vs);
    if(is16){ ((uint16_t*)K)[i]=_cvtss_sh(k,0); ((uint16_t*)V)[i]=_cvtss_sh(v,0); }
    else { ((float*)K)[i]=k; ((float*)V)[i]=v; }
  }
}
static void fill_q(int mode){
  for(int i=0;i<NQ*D;i++) qbuf[i]=frand(mode?-6.0f:-1.5f,mode?6.0f:1.5f);
  if(mode) for(int kv=0;kv<NKV;kv++)
    memcpy(qbuf+(2*kv+1)*D,qbuf+(2*kv)*D,D*sizeof(float));
}

typedef struct{int is16,ctx;} Config;
static const Config CONFIGS[]={{0,32},{0,128},{0,512},{0,2048},{0,4096},
                               {1,2048},{1,4096},{1,8192}};
#define NCFG 8
#define ROUNDS 15
#define NARM 4
static const char* ARM[NARM]={"perhead","pairshare","pairfused","pairfusedAA"};

static void run_arm(int arm,int is16,int ctx,void*K,void*V,float*attn){
  if(is16){
    if(arm==0) perhead_f16(qbuf,K,V,attn,ctx,scores,probs);
    else pair_f16(qbuf,K,V,attn,ctx,scores,probs,scores_b,probs_b,arm>=2);
  }else{
    if(arm==0) perhead_f32(qbuf,K,V,attn,ctx,scores,probs);
    else pair_f32(qbuf,K,V,attn,ctx,scores,probs,scores_b,probs_b,arm>=2);
  }
}

int main(void){
  // small/odd ctx + adversarial exactness, both dtypes + scalar_dot
  int small[]={1,3,37};
  for(int t=0;t<3;t++) for(int is16=0;is16<2;is16++) for(int mode=0;mode<2;mode++){
    int ctx=small[t]; size_t bytes=(size_t)NKV*ctx*D*(is16?2:4);
    void*K=malloc(bytes),*V=malloc(bytes);
    rng_state=12345+t*100+is16*10+mode; fill_q(mode); fill(is16,ctx,K,V,mode);
    char label[64];
    run_arm(0,is16,ctx,K,V,attn_ref);
    for(int arm=1;arm<3;arm++){
      memset(attn_out,0xA5,sizeof attn_out);
      run_arm(arm,is16,ctx,K,V,attn_out);
      snprintf(label,sizeof label,"%s ctx%d %s %s",is16?"f16":"f32",ctx,
               mode?"adv":"norm",ARM[arm]);
      check_exact(label,memcmp(attn_ref,attn_out,sizeof attn_ref)==0);
    }
    if(!is16){
      perhead_scalar(qbuf,K,V,attn_ref,ctx,scores,probs);
      memset(attn_out,0xA5,sizeof attn_out);
      pair_scalar(qbuf,K,V,attn_out,ctx,scores,probs,scores_b,probs_b);
      snprintf(label,sizeof label,"f32 ctx%d %s scalar_dot pair",ctx,mode?"adv":"norm");
      check_exact(label,memcmp(attn_ref,attn_out,sizeof attn_ref)==0);
    }
    free(K);free(V);
  }

  for(int ci=0;ci<NCFG;ci++){
    int is16=CONFIGS[ci].is16, ctx=CONFIGS[ci].ctx;
    size_t layer_bytes=(size_t)NKV*ctx*D*(is16?2:4)*2; // K+V
    int nbuf=(int)((64u<<20)/layer_bytes); if(nbuf<2)nbuf=2; if(nbuf>512)nbuf=512;
    int iters=32768/ctx; if(iters<2)iters=2; if(iters>1024)iters=1024;
    void **Ks=malloc(nbuf*sizeof(void*)),**Vs=malloc(nbuf*sizeof(void*));
    rng_state=777+ci; fill_q(0);
    for(int b=0;b<nbuf;b++){
      Ks[b]=aligned_alloc(64,layer_bytes/2); Vs[b]=aligned_alloc(64,layer_bytes/2);
      fill(is16,ctx,Ks[b],Vs[b],0);
    }
    char label[64];
    run_arm(0,is16,ctx,Ks[0],Vs[0],attn_ref);
    for(int arm=1;arm<3;arm++){
      memset(attn_out,0xA5,sizeof attn_out);
      run_arm(arm,is16,ctx,Ks[0],Vs[0],attn_out);
      snprintf(label,sizeof label,"%s ctx%d %s",is16?"f16":"f32",ctx,ARM[arm]);
      check_exact(label,memcmp(attn_ref,attn_out,sizeof attn_ref)==0);
    }
    double t[NARM][ROUNDS];
    for(int r=0;r<ROUNDS;r++){
      for(int k=0;k<NARM;k++){
        int arm=(k+r)%NARM;
        double t0=now_cpu();
        for(int it=0;it<iters;it++){
          int b=(it+r*7+arm*13)%nbuf;
          run_arm(arm,is16,ctx,Ks[b],Vs[b],attn_out);
        }
        t[arm][r]=(now_cpu()-t0)/iters; // sec per layer
        sink+=attn_out[0]+attn_out[NQ*D-1];
      }
    }
    printf("CONFIG %s ctx%d nbuf%d iters%d footprintMiB%.0f\n",
           is16?"f16":"f32",ctx,nbuf,iters,nbuf*layer_bytes/1048576.0);
    for(int arm=0;arm<NARM;arm++)
      printf("  %-12s layer_us median %.2f [%.2f..%.2f] ms/token28 %.3f\n",
             ARM[arm],median(t[arm],ROUNDS)*1e6,dmin(t[arm],ROUNDS)*1e6,
             dmax(t[arm],ROUNDS)*1e6,median(t[arm],ROUNDS)*28e3);
    // paired ratios: pairfused/perhead, pairshare/perhead,
    // pairfused/pairshare, AA/pairfused (speed = t_ref/t_arm)
    int pairs[4][2]={{0,2},{0,1},{1,2},{2,3}};
    const char* pn[4]={"pairfused/perhead","pairshare/perhead",
                       "pairfused/pairshare","AA/pairfused"};
    for(int p=0;p<4;p++){
      double ratio[ROUNDS];
      for(int r=0;r<ROUNDS;r++) ratio[r]=t[pairs[p][0]][r]/t[pairs[p][1]][r];
      printf("  PAIRED %-20s median %.4f [%.4f..%.4f]\n",pn[p],
             median(ratio,ROUNDS),dmin(ratio,ROUNDS),dmax(ratio,ROUNDS));
    }
    fflush(stdout);
    for(int b=0;b<nbuf;b++){free(Ks[b]);free(Vs[b]);}
    free(Ks);free(Vs);
  }
  printf("EXACT_FAILS %d sink %.6f\n",exact_fail,sink);
  return exact_fail?1:0;
}
