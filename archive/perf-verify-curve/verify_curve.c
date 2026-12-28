
// s425: small-N verify cost curve N=2..8 (generalizes s200 spike,
// perf-verify/verify_bench.c: Ns 1..8, per-N exactness on gate +
// logits shapes). Original s200 header follows.
// Matvec aggregate = one Qwen3-0.6B decode step's matvecs (28 layers
// + Q6 logits), repacked layouts as engine-v17: Q4 r64-nib, Q6 r32-i8.
// Kernel mirrors Rattle decode arithmetic (i16 half-accumulators split
// k<16/k>=16 for Q4, k<8/k>=8 for Q6; scale/min epilogue per
// 256-block) generalized to N activation columns sharing each weight
// load/extract. N=1 decode baseline; N=5 <=> verify k=4 drafts,
// N=9 <=> k=8 (s169 gate c(k=4)<=2.2); N=4,8 literal also measured.
// Exactness: batched token t bitwise == N=1 token t (aggregate gate
// shape) + scalar oracle on dedicated Q4/Q6 matrices.
// Attention/norm/quantize excluded: matvec = 85.7% of decode step
// (profile2); README converts c_matvec -> estimated c_step.
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static double now_s(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static uint64_t rs=0x2005eed1234567ULL;
static uint32_t rng(void){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (uint32_t)(rs>>32);}
static void *xalloc(size_t n){void*p=aligned_alloc(64,(n+63)&~(size_t)63);if(!p){perror("alloc");exit(1);}return p;}

#define MAXN 9
typedef struct{int8_t qs[256];int16_t bsums[16];float d;} Q8K;
static Q8K acts[MAXN][12];

typedef struct{
  int type,rows,cols,blocks,groups,count;
  uint8_t *u,*scales,*mins;
  float *d,*dmin,*out;
  size_t bytes; long long elem;
  const char *name;
} Mat;
static Mat mats[16]; static int nmats=0;

static void fill_mat(Mat*m,int type,int rows,int cols,const char*name,int count){
  memset(m,0,sizeof *m);
  m->type=type;m->rows=rows;m->cols=cols;m->blocks=cols/256;m->name=name;m->count=count;
  m->groups=rows/(type==4?64:32); m->elem=(long long)rows*cols;
  size_t gb=(size_t)m->groups*m->blocks;
  m->u=xalloc(gb*256*32);
  for(size_t i=0;i<gb*256*32;i++) m->u[i]= type==4?(uint8_t)rng():(uint8_t)((int)(rng()&63)-32); // Q6 c=u-32 in [-32,31]
  if(type==4){
    m->scales=xalloc(gb*8*64); m->mins=xalloc(gb*8*64);
    for(size_t i=0;i<gb*8*64;i++){m->scales[i]=rng()&63;m->mins[i]=rng()&63;}
    m->d=xalloc(gb*64*4); m->dmin=xalloc(gb*64*4);
    for(size_t i=0;i<gb*64;i++){m->d[i]=0.001f+(rng()&1023)*1e-6f;m->dmin[i]=0.0005f+(rng()&1023)*5e-7f;}
    m->bytes=gb*(256*32+8*64*2+64*8);
  }else{
    m->scales=xalloc(gb*16*32);
    for(size_t i=0;i<gb*16*32;i++) m->scales[i]=(uint8_t)((int)(rng()&63)-32);
    m->d=xalloc(gb*32*4);
    for(size_t i=0;i<gb*32;i++) m->d[i]=0.001f+(rng()&1023)*1e-6f;
    m->bytes=gb*(256*32+16*32+32*4);
  }
  m->out=xalloc((size_t)MAXN*rows*4);
}
static void add_mat(int type,int rows,int cols,const char*name,int count){
  fill_mat(&mats[nmats++],type,rows,cols,name,count);
}

// widen i16 half (16 lanes in ymm) quarters: q0=lanes0-7, q1=lanes8-15
__attribute__((target("avx2,fma"))) static inline __m256i widen_lo(__m256i v){return _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));}
__attribute__((target("avx2,fma"))) static inline __m256i widen_hi(__m256i v){return _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v,1));}

__attribute__((target("avx2,fma"),always_inline)) static inline void run_q4_impl(const Mat*m,const int N){
  const __m256i mask=_mm256_set1_epi8(0x0f);
  for(int g=0;g<m->groups;g++){
    __m256 oe[MAXN][4],oo[MAXN][4];
    for(int t=0;t<N;t++)for(int q=0;q<4;q++){oe[t][q]=_mm256_setzero_ps();oo[t][q]=_mm256_setzero_ps();}
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i se[MAXN][4],so[MAXN][4],me[MAXN][4],mo[MAXN][4];
      for(int t=0;t<N;t++)for(int q=0;q<4;q++){se[t][q]=so[t][q]=me[t][q]=mo[t][q]=_mm256_setzero_si256();}
      for(int j=0;j<8;j++){
        __m256i ae[MAXN][2],be[MAXN][2],ao[MAXN][2],bo[MAXN][2];
        for(int t=0;t<N;t++)for(int h=0;h<2;h++){ae[t][h]=be[t][h]=ao[t][h]=bo[t][h]=_mm256_setzero_si256();}
        for(int k=0;k<32;k++){
          __m256i bytes=_mm256_loadu_si256((const __m256i*)(m->u+(gb*256+j*32+k)*32));
          __m256i lo=_mm256_and_si256(bytes,mask);
          __m256i hi=_mm256_and_si256(_mm256_srli_epi16(bytes,4),mask);
          __m256i ue[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo,1))};
          __m256i uo[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi,1))};
          for(int t=0;t<N;t++){
            __m256i q=_mm256_set1_epi16(acts[t][b].qs[j*32+k]);
            if(k<16)for(int h=0;h<2;h++){
              ae[t][h]=_mm256_add_epi16(ae[t][h],_mm256_mullo_epi16(ue[h],q));
              ao[t][h]=_mm256_add_epi16(ao[t][h],_mm256_mullo_epi16(uo[h],q));
            }else for(int h=0;h<2;h++){
              be[t][h]=_mm256_add_epi16(be[t][h],_mm256_mullo_epi16(ue[h],q));
              bo[t][h]=_mm256_add_epi16(bo[t][h],_mm256_mullo_epi16(uo[h],q));
            }
          }
        }
        const uint8_t*sc=m->scales+(gb*8+j)*64,*mn=m->mins+(gb*8+j)*64;
        __m256i sce[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        __m256i sco[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+48)))};
        __m256i mne[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)mn)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+16)))};
        __m256i mno[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+48)))};
        for(int t=0;t<N;t++){
          __m256i bs=_mm256_set1_epi32(acts[t][b].bsums[2*j]+acts[t][b].bsums[2*j+1]);
          for(int h=0;h<2;h++){
            __m256i sum_e[2]={_mm256_add_epi32(widen_lo(ae[t][h]),widen_lo(be[t][h])),
                              _mm256_add_epi32(widen_hi(ae[t][h]),widen_hi(be[t][h]))};
            __m256i sum_o[2]={_mm256_add_epi32(widen_lo(ao[t][h]),widen_lo(bo[t][h])),
                              _mm256_add_epi32(widen_hi(ao[t][h]),widen_hi(bo[t][h]))};
            __m256i sc_e[2]={widen_lo(sce[h]),widen_hi(sce[h])};
            __m256i sc_o[2]={widen_lo(sco[h]),widen_hi(sco[h])};
            __m256i mn_e[2]={widen_lo(mne[h]),widen_hi(mne[h])};
            __m256i mn_o[2]={widen_lo(mno[h]),widen_hi(mno[h])};
            for(int qq=0;qq<2;qq++){int q=h*2+qq;
              se[t][q]=_mm256_add_epi32(se[t][q],_mm256_mullo_epi32(sum_e[qq],sc_e[qq]));
              so[t][q]=_mm256_add_epi32(so[t][q],_mm256_mullo_epi32(sum_o[qq],sc_o[qq]));
              me[t][q]=_mm256_add_epi32(me[t][q],_mm256_mullo_epi32(mn_e[qq],bs));
              mo[t][q]=_mm256_add_epi32(mo[t][q],_mm256_mullo_epi32(mn_o[qq],bs));
            }
          }
        }
      }
      const float*dp=m->d+gb*64,*dmp=m->dmin+gb*64;
      for(int t=0;t<N;t++){
        __m256 ad=_mm256_set1_ps(acts[t][b].d);
        for(int q=0;q<4;q++){
          __m256 de=_mm256_loadu_ps(dp+q*8), doe=_mm256_loadu_ps(dp+32+q*8);
          __m256 dme=_mm256_loadu_ps(dmp+q*8), dmo=_mm256_loadu_ps(dmp+32+q*8);
          oe[t][q]=_mm256_add_ps(oe[t][q],_mm256_mul_ps(ad,_mm256_sub_ps(
            _mm256_mul_ps(de,_mm256_cvtepi32_ps(se[t][q])),
            _mm256_mul_ps(dme,_mm256_cvtepi32_ps(me[t][q])))));
          oo[t][q]=_mm256_add_ps(oo[t][q],_mm256_mul_ps(ad,_mm256_sub_ps(
            _mm256_mul_ps(doe,_mm256_cvtepi32_ps(so[t][q])),
            _mm256_mul_ps(dmo,_mm256_cvtepi32_ps(mo[t][q])))));
        }
      }
    }
    for(int t=0;t<N;t++){
      float ev[32],ov[32];
      for(int q=0;q<4;q++){_mm256_storeu_ps(ev+q*8,oe[t][q]);_mm256_storeu_ps(ov+q*8,oo[t][q]);}
      float*out=m->out+(size_t)t*m->rows+g*64;
      for(int p=0;p<32;p++){out[2*p]=ev[p];out[2*p+1]=ov[p];}
    }
  }
}

__attribute__((target("avx2,fma"),always_inline)) static inline void run_q6_impl(const Mat*m,const int N){
  for(int g=0;g<m->groups;g++){
    __m256 out[MAXN][4];
    for(int t=0;t<N;t++)for(int q=0;q<4;q++)out[t][q]=_mm256_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i tt[MAXN][4];
      for(int t=0;t<N;t++)for(int q=0;q<4;q++)tt[t][q]=_mm256_setzero_si256();
      for(int j=0;j<16;j++){
        __m256i a[MAXN][2],bb[MAXN][2];
        for(int t=0;t<N;t++)for(int h=0;h<2;h++){a[t][h]=bb[t][h]=_mm256_setzero_si256();}
        for(int k=0;k<16;k++){
          const int8_t*cp=(const int8_t*)(m->u+(gb*256+j*16+k)*32);
          __m256i c[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)cp)),
                        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(cp+16)))};
          for(int t=0;t<N;t++){
            __m256i q=_mm256_set1_epi16(acts[t][b].qs[j*16+k]);
            if(k<8)for(int h=0;h<2;h++)a[t][h]=_mm256_add_epi16(a[t][h],_mm256_mullo_epi16(c[h],q));
            else for(int h=0;h<2;h++)bb[t][h]=_mm256_add_epi16(bb[t][h],_mm256_mullo_epi16(c[h],q));
          }
        }
        const int8_t*sc=(const int8_t*)(m->scales+(gb*16+j)*32);
        __m256i s[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        for(int t=0;t<N;t++)for(int h=0;h<2;h++){
          __m256i sum[2]={_mm256_add_epi32(widen_lo(a[t][h]),widen_lo(bb[t][h])),
                          _mm256_add_epi32(widen_hi(a[t][h]),widen_hi(bb[t][h]))};
          __m256i scq[2]={widen_lo(s[h]),widen_hi(s[h])};
          for(int qq=0;qq<2;qq++){int q=h*2+qq;
            tt[t][q]=_mm256_add_epi32(tt[t][q],_mm256_mullo_epi32(sum[qq],scq[qq]));
          }
        }
      }
      const float*dp=m->d+gb*32;
      for(int t=0;t<N;t++){
        __m256 ad=_mm256_set1_ps(acts[t][b].d);
        for(int q=0;q<4;q++)
          out[t][q]=_mm256_add_ps(out[t][q],_mm256_mul_ps(ad,
            _mm256_mul_ps(_mm256_loadu_ps(dp+q*8),_mm256_cvtepi32_ps(tt[t][q]))));
      }
    }
    for(int t=0;t<N;t++){
      float*outp=m->out+(size_t)t*m->rows+g*32;
      for(int q=0;q<4;q++)_mm256_storeu_ps(outp+q*8,out[t][q]);
    }
  }
}

__attribute__((target("avx2,fma"))) static void run_q4(const Mat*m,int N){
  switch(N){case 1:run_q4_impl(m,1);break;case 2:run_q4_impl(m,2);break;case 3:run_q4_impl(m,3);break;case 4:run_q4_impl(m,4);break;case 5:run_q4_impl(m,5);break;case 6:run_q4_impl(m,6);break;case 7:run_q4_impl(m,7);break;case 8:run_q4_impl(m,8);break;default:run_q4_impl(m,N);} }
__attribute__((target("avx2,fma"))) static void run_q6(const Mat*m,int N){
  switch(N){case 1:run_q6_impl(m,1);break;case 2:run_q6_impl(m,2);break;case 3:run_q6_impl(m,3);break;case 4:run_q6_impl(m,4);break;case 5:run_q6_impl(m,5);break;case 6:run_q6_impl(m,6);break;case 7:run_q6_impl(m,7);break;case 8:run_q6_impl(m,8);break;default:run_q6_impl(m,N);} }
static void run_mat(const Mat*m,int N){ if(m->type==4)run_q4(m,N); else run_q6(m,N); }
static void run_all(int N){ for(int i=0;i<nmats;i++)for(int c=0;c<mats[i].count;c++)run_mat(&mats[i],N); }
static void run_type(int type,int N){ for(int i=0;i<nmats;i++)if(mats[i].type==type)for(int c=0;c<mats[i].count;c++)run_mat(&mats[i],N); }

// scalar oracle, same arithmetic order
static float oracle_q4(const Mat*m,int row,int t){
  int g=row/64,p=(row%64)/2,par=row%2,ml=par*32+p;
  float out=0;
  for(int b=0;b<m->blocks;b++){
    size_t gb=(size_t)g*m->blocks+b;
    int32_t S=0,M=0;
    for(int j=0;j<8;j++){
      int32_t acc=0;
      for(int k=0;k<32;k++){
        uint8_t byte=m->u[(gb*256+j*32+k)*32+p];
        int u=par?(byte>>4):(byte&15);
        acc+=u*acts[t][b].qs[j*32+k];
      }
      S+=acc*m->scales[(gb*8+j)*64+ml];
      M+=(int32_t)m->mins[(gb*8+j)*64+ml]*(acts[t][b].bsums[2*j]+acts[t][b].bsums[2*j+1]);
    }
    out+=acts[t][b].d*(m->d[gb*64+ml]*(float)S-m->dmin[gb*64+ml]*(float)M);
  }
  return out;
}
static float oracle_q6(const Mat*m,int row,int t){
  int g=row/32,lane=row%32;
  float out=0;
  for(int b=0;b<m->blocks;b++){
    size_t gb=(size_t)g*m->blocks+b;
    int32_t T=0;
    for(int j=0;j<16;j++){
      int32_t acc=0;
      for(int k=0;k<16;k++)
        acc+=(int8_t)m->u[(gb*256+j*16+k)*32+lane]*acts[t][b].qs[j*16+k];
      T+=acc*(int8_t)m->scales[(gb*16+j)*32+lane];
    }
    out+=acts[t][b].d*(m->d[gb*32+lane]*(float)T);
  }
  return out;
}

static int cmp_d(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y?1:0;}

int main(int argc,char**argv){
  int rounds=argc>1?atoi(argv[1]):7;
  for(int t=0;t<MAXN;t++)for(int b=0;b<12;b++){
    for(int k=0;k<256;k++)acts[t][b].qs[k]=(int8_t)((int)(rng()%255)-127);
    for(int j=0;j<16;j++){int s=0;for(int k=0;k<16;k++)s+=acts[t][b].qs[j*16+k];acts[t][b].bsums[j]=s;}
    acts[t][b].d=0.01f+(rng()&1023)*1e-5f;
  }
  // correctness: dedicated small matrices vs scalar oracle, all tokens
  Mat q4,q6; fill_mat(&q4,4,128,512,"oracle_q4",1); fill_mat(&q6,6,64,512,"oracle_q6",1);
  run_q4(&q4,MAXN); run_q6(&q6,MAXN);
  long bad=0;
  for(int t=0;t<MAXN;t++){
    for(int r=0;r<128;r++){float o=oracle_q4(&q4,r,t);if(memcmp(&o,&q4.out[t*128+r],4)){if(bad<5)printf("q4 bad t=%d r=%d oracle=%f got=%f\n",t,r,o,q4.out[t*128+r]);bad++;}}
    for(int r=0;r<64;r++){float o=oracle_q6(&q6,r,t);if(memcmp(&o,&q6.out[t*64+r],4)){if(bad<10)printf("q6 bad t=%d r=%d oracle=%f got=%f\n",t,r,o,q6.out[t*64+r]);bad++;}}
  }
  printf("oracle bad=%ld (Q4 128x512 + Q6 64x512, %d tokens, bitwise)\n",bad,MAXN);
  if(bad)return 1;

  // aggregate decode-step matvec set
  add_mat(4,2048,1024,"q",28);   add_mat(4,1024,1024,"k",28);
  add_mat(4,1024,1024,"v_q4",14);add_mat(6,1024,1024,"v_q6",14);
  add_mat(4,1024,2048,"wo",28);
  add_mat(4,3072,1024,"gate",28);add_mat(4,3072,1024,"up",28);
  add_mat(4,1024,3072,"down_q4",14);add_mat(6,1024,3072,"down_q6",14);
  add_mat(6,151936,1024,"logits",1);
  long long elem=0; size_t bytes=0;
  for(int i=0;i<nmats;i++){elem+=mats[i].elem*mats[i].count;bytes+=mats[i].bytes*mats[i].count;}
  printf("aggregate elem=%lld repacked_bytes=%zu (%.1f MB)\n",elem,bytes,bytes/1e6);

  // exactness per N: batched-N vs N serial N=1, gate + logits shapes
  {
    Mat*shapes[2]={&mats[5],&mats[nmats-1]}; // gate Q4, logits Q6
    for(int si=0;si<2;si++){
      Mat*m=shapes[si];
      float *ref=xalloc((size_t)MAXN*m->rows*4);
      Q8K save[12]; memcpy(save,acts[0],sizeof save);
      for(int N=2;N<=8;N++){
        run_mat(m,N);
        memcpy(ref,m->out,(size_t)N*m->rows*4);
        long bad2=0;
        for(int t=0;t<N;t++){
          memcpy(acts[0],acts[t],sizeof save);
          run_mat(m,1);
          if(memcmp(m->out,ref+(size_t)t*m->rows,(size_t)m->rows*4))bad2++;
        }
        printf("exact %s N=%d batched-vs-serial bad_tokens=%ld/%d (bitwise)\n",
               m->name,N,bad2,N);
        if(bad2)return 1;
      }
      memcpy(acts[0],save,sizeof save);
      free(ref);
    }
  }

  const int Ns[8]={1,2,3,4,5,6,7,8};
  run_all(5); // warmup / fault-in
  // Adjacent pairing: T1 measured immediately before+after each N,
  // c = T_N / mean(T1a,T1b). Same-round pairing (s200) breaks when
  // sibling bursts land inside a multi-second round (s425 run1:
  // c(N=4)<c(N=3)); adjacent T1 brackets local contention.
  double cs_all[16][8], ts_all[16][8], t1_all[16][8];
  for(int r=0;r<rounds;r++){
    printf("round %d:",r);
    for(int i=0;i<8;i++){
      int idx=(i+r)%8, N=Ns[idx];
      double t0=now_s(); run_all(1); double t1a=now_s()-t0;
      t0=now_s(); run_all(N); double tN=now_s()-t0;
      t0=now_s(); run_all(1); double t1b=now_s()-t0;
      double t1=0.5*(t1a+t1b);
      cs_all[r][idx]=tN/t1; ts_all[r][idx]=tN; t1_all[r][idx]=t1;
      printf(" N%d=%.0fms c=%.3f",N,tN*1e3,tN/t1);
    }
    printf("\n"); fflush(stdout);
  }
  printf("\nsummary [VM t1] adjacent-paired c=T_N/mean(T1a,T1b), median of %d:\n",rounds);
  for(int i=0;i<8;i++){
    double cs[16],ts[16];
    for(int r=0;r<rounds;r++){cs[r]=cs_all[r][i];ts[r]=ts_all[r][i];}
    qsort(cs,rounds,8,cmp_d); qsort(ts,rounds,8,cmp_d);
    double med=cs[rounds/2], tmed=ts[rounds/2];
    printf("N=%d med=%.1fms c_matvec=%.3f [%.3f..%.3f] Gelem/s=%.1f c_step_est=%.3f\n",
      Ns[i],tmed*1e3,med,cs[0],cs[rounds-1],
      Ns[i]*(double)elem/tmed/1e9, 0.857*med+0.143*Ns[i]);
  }
  { double t1s[128]; int k=0;
    for(int r=0;r<rounds;r++)for(int i=0;i<8;i++)t1s[k++]=t1_all[r][i];
    qsort(t1s,k,8,cmp_d);
    printf("T1 brackets med=%.1fms [%.1f..%.1f] n=%d\n",t1s[k/2]*1e3,t1s[0]*1e3,t1s[k-1]*1e3,k); }
  double c5[16]; for(int r=0;r<rounds;r++)c5[r]=cs_all[r][4];
  qsort(c5,rounds,8,cmp_d);
  double cstep=0.857*c5[rounds/2]+0.143*5;
  printf("gate c(k=4)=c_step_est(N=5)=%.3f <=2.2 ? %s (c_matvec med=%.3f)\n",
    cstep,cstep<=2.2?"PASS":"FAIL",c5[rounds/2]);
  // checksum sink
  double s=0; for(int i=0;i<nmats;i++)s+=mats[i].out[0]+mats[i].out[mats[i].rows-1];
  printf("sink=%f\n",s);
  return 0;
}
