// s506 KV read bandwidth profile. Mirrors shipped
// engine-v19-kvauto attn_decode_pair(_f16): nq16 nkv8 d128,
// 4-acc 16-lane dot, scalar softmax, 8-acc V, no FMA.
// f16 widening: shipped kv16_load shift trick (load_shift)
// vs F16C cvtph diagnostic (load_cvt). Arms: stream,
// streamcvt, kdot, softmax, vpair, full, fullcvt, fullAA.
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
#define ROUNDS 15
static const float SCALE = 0.08838834764831845f;

typedef __m512 v16;
static inline v16 vadd(v16 a,v16 b){return _mm512_add_ps(a,b);}
static inline v16 vmul(v16 a,v16 b){return _mm512_mul_ps(a,b);}
static inline v16 vsplat(float x){return _mm512_set1_ps(x);}
static inline v16 vzero(void){return _mm512_setzero_ps();}
static inline float vreduce(v16 a){return _mm512_reduce_add_ps(a);}
static inline v16 load_f32(const float*p){return _mm512_loadu_ps(p);}
static inline v16 load_cvt(const uint16_t*p){
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));}
// Shipped kv16_load (engine.rt:235) transcribed op-for-op.
static inline v16 load_shift(const uint16_t*p){
  __m512i h=_mm512_cvtepu16_epi32(
      _mm256_loadu_si256((const __m256i*)p));
  __m512i sign=_mm512_slli_epi32(
      _mm512_and_si512(h,_mm512_set1_epi32(0x8000)),16);
  __m512i mag=_mm512_slli_epi32(
      _mm512_and_si512(h,_mm512_set1_epi32(0x7fff)),13);
  v16 f=_mm512_castsi512_ps(_mm512_or_si512(sign,mag));
  v16 finite=vmul(f,vsplat(5.192296858534828e33f)); // 2^112
  __m512i special_bits=_mm512_or_si512(sign,
      _mm512_or_si512(_mm512_set1_epi32(0x7f800000),
        _mm512_slli_epi32(
          _mm512_and_si512(h,_mm512_set1_epi32(0x03ff)),13)));
  v16 special=_mm512_castsi512_ps(special_bits);
  __mmask16 is_special=_mm512_cmpeq_epi32_mask(
      _mm512_and_si512(h,_mm512_set1_epi32(0x7c00)),
      _mm512_set1_epi32(0x7c00));
  return _mm512_mask_mov_ps(finite,is_special,special);}
// Finite-only trick (s451 form, no s277 guard): exact for
// finite f16; inf/NaN map to ~65536-98304 finite.
static inline v16 load_guardless(const uint16_t*p){
  __m512i h=_mm512_cvtepu16_epi32(
      _mm256_loadu_si256((const __m256i*)p));
  __m512i sign=_mm512_slli_epi32(
      _mm512_and_si512(h,_mm512_set1_epi32(0x8000)),16);
  __m512i mag=_mm512_slli_epi32(
      _mm512_and_si512(h,_mm512_set1_epi32(0x7fff)),13);
  v16 f=_mm512_castsi512_ps(_mm512_or_si512(sign,mag));
  return vmul(f,vsplat(5.192296858534828e33f));}
static inline void store16(float*p,v16 a){_mm512_storeu_ps(p,a);}

static float sc[NQ][MAXCTX], pr[NQ][MAXCTX], den[NQ];
static float sc2[NQ][MAXCTX];
static float qbuf[NQ*D], attn_out[NQ*D], attn_ref[NQ*D];
static double sink=0;

#define DOT2(KB,LOAD,QV,RV,SA,SB) do{ \
  v16 a0=vzero(),a1=vzero(),a2=vzero(),a3=vzero(); \
  v16 b0=vzero(),b1=vzero(),b2=vzero(),b3=vzero(); v16 k; \
  k=LOAD(KB);     a0=vadd(a0,vmul(k,QV[0])); b0=vadd(b0,vmul(k,RV[0])); \
  k=LOAD(KB+16);  a0=vadd(a0,vmul(k,QV[1])); b0=vadd(b0,vmul(k,RV[1])); \
  k=LOAD(KB+32);  a1=vadd(a1,vmul(k,QV[2])); b1=vadd(b1,vmul(k,RV[2])); \
  k=LOAD(KB+48);  a1=vadd(a1,vmul(k,QV[3])); b1=vadd(b1,vmul(k,RV[3])); \
  k=LOAD(KB+64);  a2=vadd(a2,vmul(k,QV[4])); b2=vadd(b2,vmul(k,RV[4])); \
  k=LOAD(KB+80);  a2=vadd(a2,vmul(k,QV[5])); b2=vadd(b2,vmul(k,RV[5])); \
  k=LOAD(KB+96);  a3=vadd(a3,vmul(k,QV[6])); b3=vadd(b3,vmul(k,RV[6])); \
  k=LOAD(KB+112); a3=vadd(a3,vmul(k,QV[7])); b3=vadd(b3,vmul(k,RV[7])); \
  SA=vreduce(vadd(vadd(a0,a1),vadd(a2,a3)))*SCALE; \
  SB=vreduce(vadd(vadd(b0,b1),vadd(b2,b3)))*SCALE; }while(0)

#define GEN(SUFFIX,ELEM,LOAD) \
static void kdot_##SUFFIX(const ELEM*K,int ctx,float (*out)[MAXCTX]){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*kb0=K+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){qv[c]=load_f32(qbuf+qb+c*16); \
                         rv[c]=load_f32(qbuf+rb+c*16);} \
    for(int s=0;s<ctx;s++){ float sa,sb; \
      DOT2(kb0+(size_t)s*D,LOAD,qv,rv,sa,sb); \
      out[2*kv][s]=sa; out[2*kv+1][s]=sb; } } } \
static void vpair_##SUFFIX(const ELEM*V,int ctx,float*attn){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=vzero();w[c]=vzero();} \
    for(int s=0;s<ctx;s++){ \
      v16 pa=vsplat(pr[2*kv][s]/den[2*kv]); \
      v16 pb=vsplat(pr[2*kv+1][s]/den[2*kv+1]); \
      const ELEM*vb=vb0+(size_t)s*D; \
      for(int c=0;c<8;c++){ v16 v=LOAD(vb+c*16); \
        o[c]=vadd(o[c],vmul(v,pa)); w[c]=vadd(w[c],vmul(v,pb)); } } \
    for(int c=0;c<8;c++){store16(attn+qb+c*16,o[c]); \
                         store16(attn+rb+c*16,w[c]);} } } \
static void full_##SUFFIX(const ELEM*K,const ELEM*V,int ctx,float*attn){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*kb0=K+(size_t)kv*ctx*D; \
    const ELEM*vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){qv[c]=load_f32(qbuf+qb+c*16); \
                         rv[c]=load_f32(qbuf+rb+c*16);} \
    float mx=-1000000.0f,mx_b=-1000000.0f; \
    for(int s=0;s<ctx;s++){ float sa,sb; \
      DOT2(kb0+(size_t)s*D,LOAD,qv,rv,sa,sb); \
      sc[2*kv][s]=sa; sc[2*kv+1][s]=sb; \
      if(sa>mx)mx=sa; if(sb>mx_b)mx_b=sb; } \
    float dn=0.0f,dn_b=0.0f; \
    for(int s=0;s<ctx;s++){ \
      pr[2*kv][s]=expf(sc[2*kv][s]-mx); dn+=pr[2*kv][s]; \
      pr[2*kv+1][s]=expf(sc[2*kv+1][s]-mx_b); dn_b+=pr[2*kv+1][s]; } \
    den[2*kv]=dn; den[2*kv+1]=dn_b; \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=vzero();w[c]=vzero();} \
    for(int s=0;s<ctx;s++){ \
      v16 pa=vsplat(pr[2*kv][s]/dn), pb=vsplat(pr[2*kv+1][s]/dn_b); \
      const ELEM*vb=vb0+(size_t)s*D; \
      for(int c=0;c<8;c++){ v16 v=LOAD(vb+c*16); \
        o[c]=vadd(o[c],vmul(v,pa)); w[c]=vadd(w[c],vmul(v,pb)); } } \
    for(int c=0;c<8;c++){store16(attn+qb+c*16,o[c]); \
                         store16(attn+rb+c*16,w[c]);} } } \
static double stream_##SUFFIX(const ELEM*K,const ELEM*V,size_t elems){ \
  v16 acc[8]; for(int c=0;c<8;c++)acc[c]=vzero(); \
  const ELEM*bufs[2]={K,V}; \
  for(int b=0;b<2;b++){ const ELEM*p=bufs[b]; \
    for(size_t i=0;i<elems;i+=128) \
      for(int c=0;c<8;c++)acc[c]=vadd(acc[c],LOAD(p+i+c*16)); } \
  v16 t=vadd(vadd(acc[0],acc[1]),vadd(acc[2],acc[3])); \
  t=vadd(t,vadd(vadd(acc[4],acc[5]),vadd(acc[6],acc[7]))); \
  return (double)vreduce(t); }
GEN(f32,float,load_f32)
GEN(shift,uint16_t,load_shift)
GEN(cvt,uint16_t,load_cvt)
GEN(guardless,uint16_t,load_guardless)

static void softmax_arm(int ctx){
  for(int h=0;h<NQ;h++){
    float mx=-1000000.0f;
    for(int s=0;s<ctx;s++) if(sc[h][s]>mx)mx=sc[h][s];
    float dn=0.0f;
    for(int s=0;s<ctx;s++){ pr[h][s]=expf(sc[h][s]-mx); dn+=pr[h][s]; }
    den[h]=dn;
  }
}

static uint64_t rng_state;
static float frand(float lo,float hi){
  rng_state^=rng_state<<13;rng_state^=rng_state>>7;rng_state^=rng_state<<17;
  double u=(rng_state>>11)*(1.0/9007199254740992.0);
  return (float)(lo+(hi-lo)*u);}
static double now_cpu(void){struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
  return ts.tv_sec+ts.tv_nsec*1e-9;}
static int cmpd(const void*a,const void*b){
  double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double median(const double*v,int n){
  double c[ROUNDS]; memcpy(c,v,n*sizeof(double));
  qsort(c,n,sizeof(double),cmpd);
  return n%2?c[n/2]:0.5*(c[n/2-1]+c[n/2]);}
static double dmin(const double*v,int n){double m=v[0];
  for(int i=1;i<n;i++)if(v[i]<m)m=v[i];return m;}
static double dmax(const double*v,int n){double m=v[0];
  for(int i=1;i<n;i++)if(v[i]>m)m=v[i];return m;}

enum {A_STREAM,A_STREAMCVT,A_KDOT,A_SOFTMAX,A_VPAIR,A_FULL,A_FULLCVT,A_FULLAA,A_STREAMGL,A_FULLGL,NARM};
static const char*ARM[NARM]={"stream","streamcvt","kdot","softmax",
  "vpair","full","fullcvt","fullAA","streamguardless","fullguardless"};

static void run_arm(int arm,int is16,int ctx,void*K,void*V){
  size_t elems=(size_t)NKV*ctx*D;
  if(!is16){
    switch(arm){
      case A_STREAM: case A_STREAMCVT:
        sink+=stream_f32(K,V,elems); break;
      case A_KDOT: kdot_f32(K,ctx,sc2); sink+=sc2[0][ctx-1]; break;
      case A_SOFTMAX: softmax_arm(ctx); sink+=den[0]; break;
      case A_VPAIR: vpair_f32(V,ctx,attn_out); sink+=attn_out[0]; break;
      default: full_f32(K,V,ctx,attn_out); sink+=attn_out[0];
    }
  }else{
    switch(arm){
      case A_STREAM: sink+=stream_shift(K,V,elems); break;
      case A_STREAMCVT: sink+=stream_cvt(K,V,elems); break;
      case A_KDOT: kdot_shift(K,ctx,sc2); sink+=sc2[0][ctx-1]; break;
      case A_SOFTMAX: softmax_arm(ctx); sink+=den[0]; break;
      case A_VPAIR: vpair_shift(V,ctx,attn_out); sink+=attn_out[0]; break;
      case A_FULLCVT: full_cvt(K,V,ctx,attn_out); sink+=attn_out[0]; break;
      case A_STREAMGL: sink+=stream_guardless(K,V,elems); break;
      case A_FULLGL: full_guardless(K,V,ctx,attn_out); sink+=attn_out[0]; break;
      default: full_shift(K,V,ctx,attn_out); sink+=attn_out[0];
    }
  }
}

static void fill(int is16,int ctx,void*K,void*V){
  size_t elems=(size_t)NKV*ctx*D;
  for(size_t i=0;i<elems;i++){
    float k=frand(-1.5f,1.5f), v=frand(-0.5f,0.5f);
    if(is16){((uint16_t*)K)[i]=_cvtss_sh(k,0);
             ((uint16_t*)V)[i]=_cvtss_sh(v,0);}
    else{((float*)K)[i]=k;((float*)V)[i]=v;}
  }
}

static void exactness(int is16,int ctx,void*K,void*V){
  // full (reference) fills sc/pr/den + attn_ref
  if(is16) full_shift(K,V,ctx,attn_ref);
  else full_f32(K,V,ctx,attn_ref);
  float sc_ref[NQ][MAXCTX]; memcpy(sc_ref,sc,sizeof sc);
  // kdot scores == full scores
  if(is16) kdot_shift(K,ctx,sc2); else kdot_f32(K,ctx,sc2);
  int kdot_ok=1;
  for(int h=0;h<NQ;h++)
    if(memcmp(sc_ref[h],sc2[h],ctx*sizeof(float))) kdot_ok=0;
  // vpair (probs from full) == full attn
  memset(attn_out,0xA5,sizeof attn_out);
  if(is16) vpair_shift(V,ctx,attn_out); else vpair_f32(V,ctx,attn_out);
  int vpair_ok=memcmp(attn_ref,attn_out,sizeof attn_ref)==0;
  // fullcvt == full (f16); fullAA == full
  int cvt_ok=-1;
  if(is16){ memset(attn_out,0xA5,sizeof attn_out);
    full_cvt(K,V,ctx,attn_out);
    cvt_ok=memcmp(attn_ref,attn_out,sizeof attn_ref)==0; }
  memset(attn_out,0xA5,sizeof attn_out);
  if(is16) full_shift(K,V,ctx,attn_out); else full_f32(K,V,ctx,attn_out);
  int gl_ok=-1;
  if(is16){ memset(attn_out,0xA5,sizeof attn_out);
    full_guardless(K,V,ctx,attn_out);
    gl_ok=memcmp(attn_ref,attn_out,sizeof attn_ref)==0; }
  memset(attn_out,0xA5,sizeof attn_out);
  if(is16) full_shift(K,V,ctx,attn_out); else full_f32(K,V,ctx,attn_out);
  int aa_ok=memcmp(attn_ref,attn_out,sizeof attn_ref)==0;
  printf("EXACT %s ctx%d kdot_scores %d vpair_attn %d fullcvt_attn %d "
         "fullguardless_attn %d fullAA_attn %d\n",is16?"f16":"f32",ctx,
         kdot_ok,vpair_ok,cvt_ok,gl_ok,aa_ok);
  // restore sc/pr/den from a full run for softmax/vpair timing
  if(is16) full_shift(K,V,ctx,attn_out); else full_f32(K,V,ctx,attn_out);
}

static void exhaustive_shift(void){
  uint16_t buf[16]; float out_s[16],out_c[16];
  long finite_inf_mismatch=0,nan_mismatch=0,nan_total=0;
  for(int p=0;p<65536;p++){
    for(int i=0;i<16;i++)buf[i]=(uint16_t)p;
    store16(out_s,load_shift(buf));
    store16(out_c,load_cvt(buf));
    uint32_t bs,bc; memcpy(&bs,out_s,4); memcpy(&bc,out_c,4);
    int is_nan=((p&0x7c00)==0x7c00)&&((p&0x03ff)!=0);
    if(is_nan){ nan_total++; if(bs!=bc)nan_mismatch++; }
    else if(bs!=bc) finite_inf_mismatch++;
  }
  long gl_finite_mismatch=0,gl_special_mismatch=0;
  for(int p=0;p<65536;p++){
    for(int i=0;i<16;i++)buf[i]=(uint16_t)p;
    store16(out_s,load_guardless(buf));
    store16(out_c,load_cvt(buf));
    uint32_t bs,bc; memcpy(&bs,out_s,4); memcpy(&bc,out_c,4);
    int is_special=((p&0x7c00)==0x7c00);
    if(is_special){ if(bs!=bc)gl_special_mismatch++; }
    else if(bs!=bc) gl_finite_mismatch++;
  }
  printf("EXACT guardless_vs_cvt exhaustive finite_mismatch %ld "
         "special_mismatch %ld special_total %ld\n",
         gl_finite_mismatch,gl_special_mismatch,nan_total+2);
  printf("EXACT shift_vs_cvt exhaustive finite_inf_mismatch %ld "
         "nan_mismatch %ld nan_total %ld\n",
         finite_inf_mismatch,nan_mismatch,nan_total);
}

typedef struct{int is16,ctx,hot;}Config;
static const Config CONFIGS[]={
  {0,128,0},{0,512,1},{0,2048,0},{0,4096,0},
  {1,2048,0},{1,4096,1},{1,8192,0}};
#define NCFG 7

static void bench_config(int ci){
  int is16=CONFIGS[ci].is16, ctx=CONFIGS[ci].ctx;
  size_t elems=(size_t)NKV*ctx*D;
  size_t layer_bytes=elems*(is16?2:4)*2;
  int nbuf=(int)((64u<<20)/layer_bytes);
  if(nbuf<2)nbuf=2; if(nbuf>512)nbuf=512;
  int iters=(int)((64u<<20)/layer_bytes);
  if(iters<2)iters=2; if(iters>256)iters=256;
  void**Ks=malloc(nbuf*sizeof(void*)),**Vs=malloc(nbuf*sizeof(void*));
  rng_state=4242+ci*131;
  for(int i=0;i<NQ*D;i++)qbuf[i]=frand(-1.5f,1.5f);
  for(int b=0;b<nbuf;b++){
    Ks[b]=aligned_alloc(64,elems*(is16?2:4));
    Vs[b]=aligned_alloc(64,elems*(is16?2:4));
    fill(is16,ctx,Ks[b],Vs[b]);
  }
  printf("CONFIG %s ctx%d cold layer_KV_bytes %zu nbuf %d iters %d\n",
         is16?"f16":"f32",ctx,layer_bytes,nbuf,iters);
  exactness(is16,ctx,Ks[0],Vs[0]);
  int arms[NARM],na=0;
  for(int a=0;a<NARM;a++){
    if(!is16&&(a==A_STREAMCVT||a==A_FULLCVT||a==A_STREAMGL||a==A_FULLGL))continue;
    arms[na++]=a;
  }
  static double t[NARM][ROUNDS];
  // warmup one iter each arm
  for(int ai=0;ai<na;ai++)run_arm(arms[ai],is16,ctx,Ks[0],Vs[0]);
  exactness(is16,ctx,Ks[0],Vs[0]); // restore sc/pr/den after warmup
  for(int r=0;r<ROUNDS;r++){
    for(int k=0;k<na;k++){
      int a=arms[(k+r)%na];
      double t0=now_cpu();
      for(int i=0;i<iters;i++){
        int b=(r*iters+i)%nbuf;
        run_arm(a,is16,ctx,Ks[b],Vs[b]);
      }
      t[a][r]=(now_cpu()-t0)/iters; // sec per layer
    }
  }
  for(int ai=0;ai<na;ai++){
    int a=arms[ai];
    double med=median(t[a],ROUNDS);
    double ratio[ROUNDS]; // t_arm/t_full paired
    for(int r=0;r<ROUNDS;r++)ratio[r]=t[a][r]/t[A_FULL][r];
    double gbps=(a==A_SOFTMAX)?0.0:
      (double)layer_bytes/med/1e9;
    if(a==A_KDOT||a==A_VPAIR)gbps*=0.5; // half the KV bytes
    printf("ARM %s ctx%d %-10s us_per_layer %.2f ms_per_token28 %.3f "
           "eff_GBps %.2f t_over_full_med %.4f range %.4f-%.4f\n",
           is16?"f16":"f32",ctx,ARM[a],med*1e6,med*28e3,gbps,
           median(ratio,ROUNDS),dmin(ratio,ROUNDS),dmax(ratio,ROUNDS));
  }
  { // derived paired quantities
    double fs[ROUNDS],add[ROUNDS],cv[ROUNDS],scvt[ROUNDS];
    for(int r=0;r<ROUNDS;r++){
      fs[r]=t[A_STREAM][r]/t[A_FULL][r];        // F GBps / S GBps
      add[r]=(t[A_KDOT][r]+t[A_SOFTMAX][r]+t[A_VPAIR][r])/t[A_FULL][r];
      cv[r]=t[A_FULL][r]/t[A_FULLCVT][r];       // fullcvt speedup
      scvt[r]=t[A_STREAM][r]/t[A_STREAMCVT][r]; // streamcvt speedup
    }
    printf("DERIVED %s ctx%d F_over_stream_GBps %.4f additivity_KXV_over_F "
           "%.4f",is16?"f16":"f32",ctx,median(fs,ROUNDS),
           median(add,ROUNDS));
    if(is16){ double gl[ROUNDS],sgl[ROUNDS];
      for(int r=0;r<ROUNDS;r++){ gl[r]=t[A_FULL][r]/t[A_FULLGL][r];
        sgl[r]=t[A_STREAM][r]/t[A_STREAMGL][r]; }
      printf(" fullcvt_speedup %.4f streamcvt_speedup %.4f "
             "fullguardless_speedup %.4f streamguardless_speedup %.4f",
             median(cv,ROUNDS),median(scvt,ROUNDS),
             median(gl,ROUNDS),median(sgl,ROUNDS)); }
    printf("\n");
    const char*ph[3]={"kdot","softmax","vpair"};
    int pa[3]={A_KDOT,A_SOFTMAX,A_VPAIR};
    for(int i=0;i<3;i++){
      double sh[ROUNDS];
      for(int r=0;r<ROUNDS;r++)sh[r]=t[pa[i]][r]/t[A_FULL][r];
      printf("PHASE %s ctx%d %s share_of_full %.4f\n",
             is16?"f16":"f32",ctx,ph[i],median(sh,ROUNDS));
    }
  }
  if(CONFIGS[ci].hot){
    // hot: single buffer, stream/full/fullAA (+fullcvt f16)
    void*K=Ks[0],*V=Vs[0];
    int harms[4]={A_STREAM,A_FULL,A_FULLCVT,A_FULLAA};
    int nh=is16?4:3; if(!is16){harms[2]=A_FULLAA;}
    exactness(is16,ctx,K,V);
    for(int k=0;k<nh;k++)run_arm(harms[k],is16,ctx,K,V);
    exactness(is16,ctx,K,V);
    static double ht[NARM][ROUNDS];
    for(int r=0;r<ROUNDS;r++)
      for(int k=0;k<nh;k++){
        int a=harms[(k+r)%nh];
        double t0=now_cpu();
        for(int i=0;i<iters;i++)run_arm(a,is16,ctx,K,V);
        ht[a][r]=(now_cpu()-t0)/iters;
      }
    for(int k=0;k<nh;k++){
      int a=harms[k]; double med=median(ht[a],ROUNDS);
      printf("HOT %s ctx%d %-10s us_per_layer %.2f ms_per_token28 %.3f "
             "eff_GBps %.2f hot_speedup_vs_cold_med %.4f\n",
             is16?"f16":"f32",ctx,ARM[a],med*1e6,med*28e3,
             (double)layer_bytes/med/1e9,
             median(t[a],ROUNDS)/med);
    }
  }
  for(int b=0;b<nbuf;b++){free(Ks[b]);free(Vs[b]);}
  free(Ks);free(Vs);
}

int main(void){
  exhaustive_shift();
  for(int ci=0;ci<NCFG;ci++)bench_config(ci);
  printf("SINK %.6f\n",sink);
  return 0;
}
