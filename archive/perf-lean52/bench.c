// s415/s418/s421 spikes [VM t1]. See README hypotheses.
#define _POSIX_C_SOURCE 199309L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t rngs=0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void){rngs^=rngs<<13;rngs^=rngs>>7;rngs^=rngs<<17;return rngs;}
static float frand(void){return (float)((rnd()>>40)&0xffffff)/8388608.0f-1.0f;} // [-1,1)
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
static double med(double*v,int n){qsort(v,n,8,cmpd);return v[n/2];}

/* ---------- s415 glance ---------- */
#define VOCAB 151936
#define H 1024
#define NQ 32
static int8_t *W; static float *meanabs,*devnorm,*est,*bound;
static float dense_dot(const int8_t*w,const float*h){
  __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
  for(int i=0;i<H;i+=16){
    __m128i wi=_mm_loadu_si128((const __m128i*)(w+i));
    __m256 wf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi));
    __m256 wf2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wi,8)));
    a0=_mm256_add_ps(a0,_mm256_mul_ps(wf,_mm256_loadu_ps(h+i)));
    a1=_mm256_add_ps(a1,_mm256_mul_ps(wf2,_mm256_loadu_ps(h+i+8)));
  }
  __m256 a=_mm256_add_ps(a0,a1);
  __m128 s=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
  s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s);
}
static float sketch_dot(const int8_t*w,const float*h,float ma){
  // sum(sign(w)*h) via sign-mask xor on h, then * mean|w|
  __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
  const __m256 signbit=_mm256_set1_ps(-0.0f);
  for(int i=0;i<H;i+=16){
    __m128i wi=_mm_loadu_si128((const __m128i*)(w+i));
    __m256 m0=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepi8_epi32(wi),24));
    __m256 m1=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(wi,8)),24));
    a0=_mm256_add_ps(a0,_mm256_xor_ps(_mm256_loadu_ps(h+i),_mm256_and_ps(m0,signbit)));
    a1=_mm256_add_ps(a1,_mm256_xor_ps(_mm256_loadu_ps(h+i+8),_mm256_and_ps(m1,signbit)));
  }
  __m256 a=_mm256_add_ps(a0,a1);
  __m128 s=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
  s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s)*ma;
}
static void s415(void){
  W=malloc((size_t)VOCAB*H);meanabs=malloc(VOCAB*4);devnorm=malloc(VOCAB*4);
  est=malloc(VOCAB*4);bound=malloc(VOCAB*4);
  for(size_t i=0;i<(size_t)VOCAB*H;i++){float g=(frand()+frand()+frand())/3;W[i]=(int8_t)(g*40);}
  for(int r=0;r<VOCAB;r++){double s=0;for(int i=0;i<H;i++)s+=abs(W[(size_t)r*H+i]);
    meanabs[r]=(float)(s/H);double d=0;for(int i=0;i<H;i++){double e=abs(W[(size_t)r*H+i])-meanabs[r];d+=e*e;}
    devnorm[r]=(float)sqrt(d);}
  static float qs[NQ][H];
  for(int q=0;q<NQ;q++){int row=(int)(rnd()%VOCAB);
    for(int i=0;i<H;i++)qs[q][i]=W[(size_t)row*H+i]*0.05f+frand()*0.7f;}
  double td[7],tg[7];long surv_tot=0;int argok=0;
  for(int round=0;round<7;round++){
    double t0=now_s();int dense_arg[NQ];
    for(int q=0;q<NQ;q++){float best=-1e30f;int ba=-1;
      for(int r=0;r<VOCAB;r++){float d=dense_dot(W+(size_t)r*H,qs[q]);if(d>best){best=d;ba=r;}}
      dense_arg[q]=ba;}
    td[round]=now_s()-t0;
    t0=now_s();long surv=0;
    for(int q=0;q<NQ;q++){
      double hn=0;for(int i=0;i<H;i++)hn+=(double)qs[q][i]*qs[q][i];hn=sqrt(hn);
      int seed=-1;float se=-1e30f;
      for(int r=0;r<VOCAB;r++){est[r]=sketch_dot(W+(size_t)r*H,qs[q],meanabs[r]);
        bound[r]=(float)(hn*devnorm[r]);if(est[r]>se){se=est[r];seed=r;}}
      float best=dense_dot(W+(size_t)seed*H,qs[q]);int ba=seed;surv++;
      for(int r=0;r<VOCAB;r++){if(r==seed)continue;
        if(est[r]+bound[r]>=best){surv++;float d=dense_dot(W+(size_t)r*H,qs[q]);
          if(d>best){best=d;ba=r;}}}
      if(round==0&&ba==dense_arg[q])argok++;
    }
    tg[round]=now_s()-t0;surv_tot=surv;
  }
  printf("s415 glance: dense %.3fs glance %.3fs paired_ratio %.3f [VM t1] survivors %.1f/%d (%.2f%%) argmax_ok %d/%d\n",
    med(td,7),med(tg,7),med(tg,7)/med(td,7),(double)surv_tot/NQ,VOCAB,
    100.0*surv_tot/NQ/VOCAB,argok,NQ);
}

/* ---------- s418 prefix reuse ---------- */
static void s418(double pp_tok_s){
  const int prefix=512,suffix=32;const size_t bpt=229376; // KV f32 B/token
  size_t bytes=(size_t)(prefix+suffix)*bpt;
  uint8_t *src=malloc(bytes),*dst=malloc(bytes);
  for(size_t i=0;i<bytes;i+=4096)src[i]=(uint8_t)i;
  // block hash lookup: 32-token blocks, FNV over token ids (ids only)
  int ids[544];for(int i=0;i<544;i++)ids[i]=(int)(rnd()%150000);
  double tc[9];
  for(int round=0;round<9;round++){
    double t0=now_s();volatile uint64_t acc=0;
    for(int b=0;b<prefix/32;b++){uint64_t h=1469598103934665603ULL;
      for(int i=0;i<32;i++){h^=(uint64_t)ids[b*32+i];h*=1099511628211ULL;}acc+=h;}
    memcpy(dst,src,(size_t)prefix*bpt);
    tc[round]=now_s()-t0;(void)acc;
  }
  int same=memcmp(src,dst,(size_t)prefix*bpt)==0;
  double copy=med(tc,9),recompute=prefix/pp_tok_s;
  double full=(prefix+suffix)/pp_tok_s,reuse=copy+suffix/pp_tok_s;
  printf("s418 prefix: copy+hash %.4fs (%.1f GB/s) memcmp_identical %d recompute_prefix_modelled %.3fs @pp%.1f tok/s speedup_prefix %.1fx wall_512+32 %.2fx [VM t1]\n",
    copy,(double)prefix*bpt/copy/1e9,same,recompute,pp_tok_s,recompute/copy,full/reuse);
  free(src);free(dst);
}

/* ---------- s421 attention ---------- */
#define NQh 16
#define NKV 8
#define D 128
static float *Kc,*Vc,*Q,*outA,*outB,*scores,*probs;
static void attn_base(int ctx){
  for(int kv=0;kv<NKV;kv++){
    const float*kbase=Kc+(size_t)kv*ctx*D,*vbase=Vc+(size_t)kv*ctx*D;
    for(int g=0;g<2;g++){int head=2*kv+g;const float*q=Q+head*D;
      float mx=-1e30f;
      for(int s=0;s<ctx;s++){const float*k=kbase+(size_t)s*D;
        __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        for(int i=0;i<D;i+=32){
          a0=_mm256_add_ps(a0,_mm256_mul_ps(_mm256_loadu_ps(k+i),_mm256_loadu_ps(q+i)));
          a1=_mm256_add_ps(a1,_mm256_mul_ps(_mm256_loadu_ps(k+i+8),_mm256_loadu_ps(q+i+8)));
          a2=_mm256_add_ps(a2,_mm256_mul_ps(_mm256_loadu_ps(k+i+16),_mm256_loadu_ps(q+i+16)));
          a3=_mm256_add_ps(a3,_mm256_mul_ps(_mm256_loadu_ps(k+i+24),_mm256_loadu_ps(q+i+24)));}
        __m256 a=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
        __m128 ss=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
        ss=_mm_hadd_ps(ss,ss);ss=_mm_hadd_ps(ss,ss);
        scores[s]=_mm_cvtss_f32(ss)*0.08838835f;if(scores[s]>mx)mx=scores[s];}
      float denom=0;for(int s=0;s<ctx;s++){probs[s]=expf(scores[s]-mx);denom+=probs[s];}
      float*o=outA+head*D;memset(o,0,D*4);
      for(int s=0;s<ctx;s++){const float*v=vbase+(size_t)s*D;__m256 p=_mm256_set1_ps(probs[s]/denom);
        for(int i=0;i<D;i+=8)_mm256_storeu_ps(o+i,_mm256_add_ps(_mm256_loadu_ps(o+i),
          _mm256_mul_ps(_mm256_loadu_ps(v+i),p)));}
    }
  }
}
// pair-shared K/V loads (pair_fused shape, register V acc);
// mode1 adds software prefetch only (2-row K loop in both);
// per-head/per-row arithmetic order identical to attn_base.
static void attn_fast(int ctx,int mode){
  static float sc[2][8192],pr[2][8192];
  for(int kv=0;kv<NKV;kv++){
    const float*kbase=Kc+(size_t)kv*ctx*D,*vbase=Vc+(size_t)kv*ctx*D;
    const float*q0=Q+(2*kv)*D,*q1=Q+(2*kv+1)*D;
    float mx0=-1e30f,mx1=-1e30f;
    for(int s=0;s<ctx;s+=2){
      if(mode&&s+8<ctx)_mm_prefetch((const char*)(kbase+(size_t)(s+8)*D),_MM_HINT_T0);
      for(int r=0;r<2&&s+r<ctx;r++){const float*k=kbase+(size_t)(s+r)*D;
        __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        __m256 b0=_mm256_setzero_ps(),b1=_mm256_setzero_ps(),b2=_mm256_setzero_ps(),b3=_mm256_setzero_ps();
        for(int i=0;i<D;i+=32){__m256 k0=_mm256_loadu_ps(k+i),k1=_mm256_loadu_ps(k+i+8),
            k2=_mm256_loadu_ps(k+i+16),k3=_mm256_loadu_ps(k+i+24);
          a0=_mm256_add_ps(a0,_mm256_mul_ps(k0,_mm256_loadu_ps(q0+i)));
          a1=_mm256_add_ps(a1,_mm256_mul_ps(k1,_mm256_loadu_ps(q0+i+8)));
          a2=_mm256_add_ps(a2,_mm256_mul_ps(k2,_mm256_loadu_ps(q0+i+16)));
          a3=_mm256_add_ps(a3,_mm256_mul_ps(k3,_mm256_loadu_ps(q0+i+24)));
          b0=_mm256_add_ps(b0,_mm256_mul_ps(k0,_mm256_loadu_ps(q1+i)));
          b1=_mm256_add_ps(b1,_mm256_mul_ps(k1,_mm256_loadu_ps(q1+i+8)));
          b2=_mm256_add_ps(b2,_mm256_mul_ps(k2,_mm256_loadu_ps(q1+i+16)));
          b3=_mm256_add_ps(b3,_mm256_mul_ps(k3,_mm256_loadu_ps(q1+i+24)));}
        __m256 a=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
        __m256 b=_mm256_add_ps(_mm256_add_ps(b0,b1),_mm256_add_ps(b2,b3));
        __m128 sa=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
        __m128 sb=_mm_add_ps(_mm256_castps256_ps128(b),_mm256_extractf128_ps(b,1));
        sa=_mm_hadd_ps(sa,sa);sa=_mm_hadd_ps(sa,sa);
        sb=_mm_hadd_ps(sb,sb);sb=_mm_hadd_ps(sb,sb);
        sc[0][s+r]=_mm_cvtss_f32(sa)*0.08838835f;sc[1][s+r]=_mm_cvtss_f32(sb)*0.08838835f;
        if(sc[0][s+r]>mx0)mx0=sc[0][s+r];if(sc[1][s+r]>mx1)mx1=sc[1][s+r];}
    }
    float dn0=0,dn1=0;
    for(int s=0;s<ctx;s++){pr[0][s]=expf(sc[0][s]-mx0);dn0+=pr[0][s];
                           pr[1][s]=expf(sc[1][s]-mx1);dn1+=pr[1][s];}
    float*o0=outB+(2*kv)*D,*o1=outB+(2*kv+1)*D;
    __m256 acc0[16],acc1[16];
    for(int i=0;i<16;i++)acc0[i]=acc1[i]=_mm256_setzero_ps();
    for(int s=0;s<ctx;s++){
      if(mode&&s+8<ctx)_mm_prefetch((const char*)(vbase+(size_t)(s+8)*D),_MM_HINT_T0);
      const float*v=vbase+(size_t)s*D;
      __m256 p0=_mm256_set1_ps(pr[0][s]/dn0),p1=_mm256_set1_ps(pr[1][s]/dn1);
      for(int i=0;i<16;i++){__m256 vv=_mm256_loadu_ps(v+i*8);
        acc0[i]=_mm256_add_ps(acc0[i],_mm256_mul_ps(vv,p0));
        acc1[i]=_mm256_add_ps(acc1[i],_mm256_mul_ps(vv,p1));}
    }
    for(int i=0;i<16;i++){_mm256_storeu_ps(o0+i*8,acc0[i]);_mm256_storeu_ps(o1+i*8,acc1[i]);}
  }
}
static void s421(int ctx){
  Kc=malloc((size_t)NKV*ctx*D*4);Vc=malloc((size_t)NKV*ctx*D*4);
  Q=malloc(NQh*D*4);outA=malloc(NQh*D*4);outB=malloc(NQh*D*4);
  scores=malloc(ctx*4);probs=malloc(ctx*4);
  for(size_t i=0;i<(size_t)NKV*ctx*D;i++){Kc[i]=frand()*0.5f;Vc[i]=frand()*0.5f;}
  for(int i=0;i<NQh*D;i++)Q[i]=frand()*0.5f;
  attn_base(ctx);attn_fast(ctx,1);
  int same=memcmp(outA,outB,NQh*D*4)==0;
  int reps=ctx<=1024?200:50;double ta[7],tb[7];
  for(int r=0;r<7;r++){double t0=now_s();for(int i=0;i<reps;i++)attn_fast(ctx,0);ta[r]=now_s()-t0;
    t0=now_s();for(int i=0;i<reps;i++)attn_fast(ctx,1);tb[r]=now_s()-t0;}
  printf("s421 attn ctx%d: pair_base %.2f us/layer fast %.2f us/layer paired %.3fx bit_identical %d [VM t1]\n",
    ctx,med(ta,7)/reps*1e6,med(tb,7)/reps*1e6,med(ta,7)/med(tb,7),same);
  free(Kc);free(Vc);free(Q);free(outA);free(outB);free(scores);free(probs);
}
int main(int argc,char**argv){
  double pp=argc>1?atof(argv[1]):64.0;
  s415();s418(pp);s421(1024);s421(4096);return 0;
}
