// s498 fusion attn softmax online probe. Mirrors shipped
// engine-v19-kvauto attn_decode_pair: nq16 nkv8 d128, 4-acc
// 16-lane dot, scalar softmax, 8-acc V, no FMA. Arms:
// pairfused (shipped 3-phase), online (per-elem), block32,
// block64, pairfusedAA control.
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
static const float SCALE = 0.08838834764831845f;

typedef __m512 v16;
static inline v16 vadd(v16 a,v16 b){return _mm512_add_ps(a,b);}
static inline v16 vmul(v16 a,v16 b){return _mm512_mul_ps(a,b);}
static inline v16 vsplat(float x){return _mm512_set1_ps(x);}
static inline v16 vzero(void){return _mm512_setzero_ps();}
static inline float vreduce(v16 a){return _mm512_reduce_add_ps(a);}
static inline v16 load_f32(const float*p){return _mm512_loadu_ps(p);}
static inline v16 load_f16(const uint16_t*p){
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));}
static inline void store16(float*p,v16 a){_mm512_storeu_ps(p,a);}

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

#define VACC(VB,LOAD,PA,PB,O,W) do{ \
  for(int c=0;c<8;c++){ v16 v=LOAD(VB+c*16); \
    O[c]=vadd(O[c],vmul(v,PA)); W[c]=vadd(W[c],vmul(v,PB)); } }while(0)

#define GEN(SUFFIX,ELEM,LOAD) \
static void pairfused_##SUFFIX(const float*q,const ELEM*K,const ELEM*V, \
    float*attn,int ctx,float*scores,float*probs,float*scores_b,float*probs_b){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*kb0=K+(size_t)kv*ctx*D; const ELEM*vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){qv[c]=load_f32(q+qb+c*16);rv[c]=load_f32(q+rb+c*16);} \
    float mx=-1000000.0f,mx_b=-1000000.0f; \
    for(int s=0;s<ctx;s++){ float sa,sb; \
      DOT2(kb0+(size_t)s*D,LOAD,qv,rv,sa,sb); \
      scores[s]=sa; scores_b[s]=sb; \
      if(sa>mx)mx=sa; if(sb>mx_b)mx_b=sb; } \
    float denom=0.0f,denom_b=0.0f; \
    for(int s=0;s<ctx;s++){ probs[s]=expf(scores[s]-mx); denom+=probs[s]; \
      probs_b[s]=expf(scores_b[s]-mx_b); denom_b+=probs_b[s]; } \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=vzero();w[c]=vzero();} \
    for(int s=0;s<ctx;s++){ \
      v16 pa=vsplat(probs[s]/denom), pb=vsplat(probs_b[s]/denom_b); \
      VACC(vb0+(size_t)s*D,LOAD,pa,pb,o,w); } \
    for(int c=0;c<8;c++){store16(attn+qb+c*16,o[c]);store16(attn+rb+c*16,w[c]);} \
  } } \
static void online_##SUFFIX(const float*q,const ELEM*K,const ELEM*V, \
    float*attn,int ctx){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*kb0=K+(size_t)kv*ctx*D; const ELEM*vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){qv[c]=load_f32(q+qb+c*16);rv[c]=load_f32(q+rb+c*16);} \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=vzero();w[c]=vzero();} \
    float mx=-1000000.0f,mx_b=-1000000.0f,denom=0.0f,denom_b=0.0f; \
    for(int s=0;s<ctx;s++){ float sa,sb; \
      DOT2(kb0+(size_t)s*D,LOAD,qv,rv,sa,sb); \
      if(sa>mx){ float f=expf(mx-sa); v16 fv=vsplat(f); \
        for(int c=0;c<8;c++)o[c]=vmul(o[c],fv); denom*=f; mx=sa; } \
      if(sb>mx_b){ float f=expf(mx_b-sb); v16 fv=vsplat(f); \
        for(int c=0;c<8;c++)w[c]=vmul(w[c],fv); denom_b*=f; mx_b=sb; } \
      float pa_=expf(sa-mx), pb_=expf(sb-mx_b); \
      denom+=pa_; denom_b+=pb_; \
      v16 pa=vsplat(pa_), pb=vsplat(pb_); \
      VACC(vb0+(size_t)s*D,LOAD,pa,pb,o,w); } \
    v16 da=vsplat(denom), db=vsplat(denom_b); \
    for(int c=0;c<8;c++){store16(attn+qb+c*16,_mm512_div_ps(o[c],da)); \
      store16(attn+rb+c*16,_mm512_div_ps(w[c],db));} \
  } } \
static void block_##SUFFIX(const float*q,const ELEM*K,const ELEM*V, \
    float*attn,int ctx,int B){ \
  for(int kv=0;kv<NKV;kv++){ \
    const ELEM*kb0=K+(size_t)kv*ctx*D; const ELEM*vb0=V+(size_t)kv*ctx*D; \
    int qb=(2*kv)*D, rb=qb+D; v16 qv[8],rv[8]; \
    for(int c=0;c<8;c++){qv[c]=load_f32(q+qb+c*16);rv[c]=load_f32(q+rb+c*16);} \
    v16 o[8],w[8]; for(int c=0;c<8;c++){o[c]=vzero();w[c]=vzero();} \
    float mx=-1000000.0f,mx_b=-1000000.0f,denom=0.0f,denom_b=0.0f; \
    float bs[64],bsb[64]; \
    for(int s0=0;s0<ctx;s0+=B){ int bn=ctx-s0<B?ctx-s0:B; \
      float bmx=-1000000.0f,bmx_b=-1000000.0f; \
      for(int i=0;i<bn;i++){ float sa,sb; \
        DOT2(kb0+(size_t)(s0+i)*D,LOAD,qv,rv,sa,sb); \
        bs[i]=sa; bsb[i]=sb; \
        if(sa>bmx)bmx=sa; if(sb>bmx_b)bmx_b=sb; } \
      if(bmx>mx){ float f=expf(mx-bmx); v16 fv=vsplat(f); \
        for(int c=0;c<8;c++)o[c]=vmul(o[c],fv); denom*=f; mx=bmx; } \
      if(bmx_b>mx_b){ float f=expf(mx_b-bmx_b); v16 fv=vsplat(f); \
        for(int c=0;c<8;c++)w[c]=vmul(w[c],fv); denom_b*=f; mx_b=bmx_b; } \
      for(int i=0;i<bn;i++){ float pa_=expf(bs[i]-mx),pb_=expf(bsb[i]-mx_b); \
        denom+=pa_; denom_b+=pb_; \
        v16 pa=vsplat(pa_),pb=vsplat(pb_); \
        VACC(vb0+(size_t)(s0+i)*D,LOAD,pa,pb,o,w); } } \
    v16 da=vsplat(denom), db=vsplat(denom_b); \
    for(int c=0;c<8;c++){store16(attn+qb+c*16,_mm512_div_ps(o[c],da)); \
      store16(attn+rb+c*16,_mm512_div_ps(w[c],db));} \
  } }
GEN(f32,float,load_f32)
GEN(f16,uint16_t,load_f16)

static uint64_t rng_state;
static float frand(float lo,float hi){
  rng_state^=rng_state<<13;rng_state^=rng_state>>7;rng_state^=rng_state<<17;
  double u=(rng_state>>11)*(1.0/9007199254740992.0);
  return (float)(lo+(hi-lo)*u);}
static double now_cpu(void){struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static int cmpd(const void*a,const void*b){
  double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double median(double*v,int n){double*c=malloc(n*sizeof(double));
  memcpy(c,v,n*sizeof(double));qsort(c,n,sizeof(double),cmpd);
  double m=n%2?c[n/2]:0.5*(c[n/2-1]+c[n/2]);free(c);return m;}
static double dmin(double*v,int n){double m=v[0];
  for(int i=1;i<n;i++)if(v[i]<m)m=v[i];return m;}
static double dmax(double*v,int n){double m=v[0];
  for(int i=1;i<n;i++)if(v[i]>m)m=v[i];return m;}

static float scores[MAXCTX],probs[MAXCTX],scores_b[MAXCTX],probs_b[MAXCTX];
static float qbuf[NQ*D],attn_ref[NQ*D],attn_out[NQ*D];
static double sink=0;

// mode 0 normal, 1 adversarial, 2 late-max (K row s scaled by s/ctx*8)
static void fill(int is16,int ctx,void*K,void*V,int mode){
  float ks=mode==1?6.0f:1.5f, vs=mode==1?40.0f:0.5f;
  for(int kv=0;kv<NKV;kv++)for(int s=0;s<ctx;s++){
    float ksc=mode==2?(0.1f+8.0f*(float)s/(float)ctx):1.0f;
    for(int i=0;i<D;i++){
      size_t idx=((size_t)kv*ctx+s)*D+i;
      float k=frand(-ks,ks)*ksc, v=frand(-vs,vs);
      if(is16){((uint16_t*)K)[idx]=_cvtss_sh(k,0);
               ((uint16_t*)V)[idx]=_cvtss_sh(v,0);}
      else{((float*)K)[idx]=k;((float*)V)[idx]=v;}}}}
static void fill_q(int mode){
  for(int i=0;i<NQ*D;i++)qbuf[i]=frand(mode==1?-6.0f:-1.5f,mode==1?6.0f:1.5f);}

#define NARM 5
static const char*ARM[NARM]={"pairfused","online","block32","block64","pairfusedAA"};
static void run_arm(int arm,int is16,int ctx,void*K,void*V,float*attn){
  if(is16){
    if(arm==1)online_f16(qbuf,K,V,attn,ctx);
    else if(arm==2)block_f16(qbuf,K,V,attn,ctx,32);
    else if(arm==3)block_f16(qbuf,K,V,attn,ctx,64);
    else pairfused_f16(qbuf,K,V,attn,ctx,scores,probs,scores_b,probs_b);
  }else{
    if(arm==1)online_f32(qbuf,K,V,attn,ctx);
    else if(arm==2)block_f32(qbuf,K,V,attn,ctx,32);
    else if(arm==3)block_f32(qbuf,K,V,attn,ctx,64);
    else pairfused_f32(qbuf,K,V,attn,ctx,scores,probs,scores_b,probs_b);
  }}

static void numerics(const char*label,int is16,int ctx,void*K,void*V){
  run_arm(0,is16,ctx,K,V,attn_ref);
  for(int arm=1;arm<NARM;arm++){
    memset(attn_out,0xA5,sizeof attn_out);
    run_arm(arm,is16,ctx,K,V,attn_out);
    double maxabs=0,num=0,den=0; int bad=0;
    for(int i=0;i<NQ*D;i++){
      double d=(double)attn_out[i]-attn_ref[i];
      if(!isfinite(attn_out[i]))bad++;
      if(fabs(d)>maxabs)maxabs=fabs(d);
      num+=d*d; den+=(double)attn_ref[i]*attn_ref[i];}
    printf("NUM %-22s %-12s max_abs %.3e rel_l2 %.3e nonfinite %d exact %d\n",
      label,ARM[arm],maxabs,den>0?sqrt(num/den):0,bad,
      memcmp(attn_ref,attn_out,sizeof attn_ref)==0);
  }}

typedef struct{int is16,ctx;}Config;
static const Config CONFIGS[]={{0,128},{0,512},{0,2048},{0,4096},{1,4096},{1,8192}};
#define NCFG 6
#define ROUNDS 15

int main(void){
  int small[]={1,3,37};
  for(int t=0;t<3;t++)for(int is16=0;is16<2;is16++)for(int mode=0;mode<3;mode++){
    int ctx=small[t]; size_t bytes=(size_t)NKV*ctx*D*(is16?2:4);
    void*K=malloc(bytes),*V=malloc(bytes);
    rng_state=12345+t*100+is16*10+mode; fill_q(mode); fill(is16,ctx,K,V,mode);
    char label[64]; snprintf(label,sizeof label,"%s ctx%d mode%d",
      is16?"f16":"f32",ctx,mode);
    numerics(label,is16,ctx,K,V); free(K);free(V);}
  // adversarial + late-max at ctx512 f32 / ctx4096 f16
  {int cfgs[2][2]={{0,512},{1,4096}};
   for(int t=0;t<2;t++)for(int mode=1;mode<3;mode++){
    int is16=cfgs[t][0],ctx=cfgs[t][1];
    size_t bytes=(size_t)NKV*ctx*D*(is16?2:4);
    void*K=malloc(bytes),*V=malloc(bytes);
    rng_state=999+t*10+mode; fill_q(mode); fill(is16,ctx,K,V,mode);
    char label[64]; snprintf(label,sizeof label,"%s ctx%d mode%d",
      is16?"f16":"f32",ctx,mode);
    numerics(label,is16,ctx,K,V); free(K);free(V);}}

  for(int ci=0;ci<NCFG;ci++){
    int is16=CONFIGS[ci].is16,ctx=CONFIGS[ci].ctx;
    size_t layer_bytes=(size_t)NKV*ctx*D*(is16?2:4)*2;
    int nbuf=(int)((64u<<20)/layer_bytes); if(nbuf<2)nbuf=2; if(nbuf>512)nbuf=512;
    int iters=32768/ctx; if(iters<2)iters=2; if(iters>1024)iters=1024;
    void**Ks=malloc(nbuf*sizeof(void*)),**Vs=malloc(nbuf*sizeof(void*));
    rng_state=777+ci; fill_q(0);
    for(int b=0;b<nbuf;b++){
      Ks[b]=aligned_alloc(64,layer_bytes/2);Vs[b]=aligned_alloc(64,layer_bytes/2);
      fill(is16,ctx,Ks[b],Vs[b],0);}
    char label[64]; snprintf(label,sizeof label,"%s ctx%d norm",
      is16?"f16":"f32",ctx);
    numerics(label,is16,ctx,Ks[0],Vs[0]);
    double t[NARM][ROUNDS];
    for(int r=0;r<ROUNDS;r++)for(int k=0;k<NARM;k++){
      int arm=(k+r)%NARM; double t0=now_cpu();
      for(int it=0;it<iters;it++){
        int b=(it+r*7+arm*13)%nbuf;
        run_arm(arm,is16,ctx,Ks[b],Vs[b],attn_out);}
      t[arm][r]=(now_cpu()-t0)/iters;
      sink+=attn_out[0]+attn_out[NQ*D-1];}
    printf("CONFIG %s ctx%d nbuf%d iters%d footprintMiB%.0f\n",
      is16?"f16":"f32",ctx,nbuf,iters,nbuf*layer_bytes/1048576.0);
    for(int arm=0;arm<NARM;arm++)
      printf("  %-12s layer_us median %.2f [%.2f..%.2f] ms/token28 %.3f\n",
        ARM[arm],median(t[arm],ROUNDS)*1e6,dmin(t[arm],ROUNDS)*1e6,
        dmax(t[arm],ROUNDS)*1e6,median(t[arm],ROUNDS)*28e3);
    for(int arm=1;arm<NARM;arm++){
      double ratio[ROUNDS];
      for(int r=0;r<ROUNDS;r++)ratio[r]=t[0][r]/t[arm][r];
      printf("  PAIRED %-12s/A median %.4f [%.4f..%.4f]\n",ARM[arm],
        median(ratio,ROUNDS),dmin(ratio,ROUNDS),dmax(ratio,ROUNDS));}
    fflush(stdout);
    for(int b=0;b<nbuf;b++){free(Ks[b]);free(Vs[b]);}
    free(Ks);free(Vs);}
  printf("DONE sink %.6f\n",sink);
  return 0;
}
