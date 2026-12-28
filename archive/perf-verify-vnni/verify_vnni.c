// s232: VNNI small-n batched verify kernel spike (follow-up to s200).
// s200 row-lane batching failed the s169 gate: c(k=4) ~= 4.2 steps
// vs gate <= 2.2. This spike tries the dot-product form s200 named:
// lane = row, vpdpbusd over k-groups of 4.
//
// Layout (verify-specific repack, unpacked u8 weights):
//   W[g16][block][gc][lane16][4k]  gc = 0..63 global k-chunk of 4
//   lane = row within group of 16; one 64B vector = 16 rows x 4k,
//   its 32B halves are the 8-row ymm form. Weight vector loaded once
//   and dotted against N=5 token activation vectors (q 4B broadcast
//   across lanes, precomputed per token/block/gc).
//   Q4 u in 0..15 exact; Q6 stored u=c+32 in 0..63, correction
//   -32*bsum16 folded into the integer epilogue (exact).
// Epilogue mirrors engine-v17/s200 arithmetic exactly: integer
// S = sum_j scale_j*acc_j, M = sum_j min_j*bsum_j (Q4), then per
// 256-block out += ad*(d*S - dmin*M) (Q4) / ad*(d*T) (Q6), f32,
// -ffp-contract=off. Bitwise vs 5 row-lane decode steps is the gate.
//
// Aggregate = one Qwen3-0.6B decode step's matvecs, same shapes /
// counts as s200 (596.0M elem). Baseline denominator is the s200
// row-lane decode kernel at N=1 (decode today); VNNI N=1 also
// reported. Attention/norm/quantize excluded: c_step_est =
// 0.857*c_matvec + 0.143*N (matvec 85.7% of decode step, profile2).
//
// Memory: VM RAM is shared with sibling workers, so exactness runs
// layout phases sequentially and the bench shards the aggregate in
// halves (counts halved, logits rows halved), holding both layouts
// per shard (~553 MB) and interleaving all variants back-to-back
// per shard; weights deterministic per mat seed. Headline is
// same-round paired c = T_variant / T_rowlane1 (times summed over
// shards), median of rounds. Repack/build time
// is excluded (one-time at load, as decode repack is); activation
// broadcast prep excluded (est. <1%: ~141 distinct activations x
// 5 tok x ~8 blk x 64 vec stores ~= 0.36M stores vs ~200M+ instr).
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static void *xalloc(size_t n){void*p=aligned_alloc(64,(n+63)&~(size_t)63);if(!p){perror("alloc");exit(1);}return p;}
static void loadavg(char*buf,size_t n){FILE*f=fopen("/proc/loadavg","r");if(f){if(!fgets(buf,n,f))buf[0]=0;fclose(f);}else buf[0]=0;char*nl=strchr(buf,'\n');if(nl)*nl=0;}

#define MAXN 5
typedef struct{int8_t qs[256];int16_t bsums[16];float d;} Q8K;
static Q8K acts[MAXN][12];
static int bsum4[MAXN][12][8];   // sum q over Q4 subblock j (32k)
static int bsum6[MAXN][12][16];  // sum q over Q6 subblock j (16k)
static uint8_t Ab[MAXN][12][64][64] __attribute__((aligned(64))); // q[gc*4..+4) x16 lanes

typedef struct{
  int type,rows,cols,blocks,count;
  const char *name;
  uint64_t seed;
  long long elem;
  size_t bytes_rl,bytes_vn,bytes_vn_nib;
  float *out,*ref; // [MAXN][rows]
  uint8_t *rl_u,*rl_sc,*rl_mn; float *rl_d,*rl_dmin;
  uint8_t *vn_w,*vn_w4n,*vn_sc,*vn_mn; float *vn_d,*vn_dmin;
} Mat;
static Mat mats[16]; static int nmats=0;

// ---- deterministic logical weight generation (per mat seed) ----
typedef struct{uint64_t s,buf;int bits;} BitGen;
static uint64_t bg_next(BitGen*g){uint64_t x=g->s;x^=x>>12;x^=x<<25;x^=x>>27;g->s=x;return x*0x2545F4914F6CDD1DULL;}
static uint32_t bg_get(BitGen*g,int n){
  if(g->bits<n){g->buf=bg_next(g);g->bits=64;}
  uint32_t v=(uint32_t)(g->buf&((1ULL<<n)-1));g->buf>>=n;g->bits-=n;return v;
}
// source chunk: u[nr][cols] (Q4 0..15, Q6 c+32 0..63),
// sc[nr][blocks][16], mn[nr][blocks][8] (Q4), d/dmin[nr][blocks]
typedef struct{uint8_t*u,*sc,*mn;float*d,*dmin;} Src;
static void gen_chunk(const Mat*m,int nr,BitGen*g,Src*src){
  int J=m->type==4?8:16;
  for(int lr=0;lr<nr;lr++)for(int b=0;b<m->blocks;b++){
    uint8_t*u=src->u+((size_t)lr*m->cols+b*256);
    if(m->type==4)for(int k=0;k<256;k++)u[k]=(uint8_t)bg_get(g,4);
    else for(int k=0;k<256;k++)u[k]=(uint8_t)bg_get(g,6);
    uint8_t*sc=src->sc+((size_t)lr*m->blocks+b)*16;
    for(int j=0;j<J;j++)sc[j]=(uint8_t)bg_get(g,6); // Q4 0..63; Q6 bits of -32..31
    if(m->type==4){
      uint8_t*mn=src->mn+((size_t)lr*m->blocks+b)*8;
      for(int j=0;j<8;j++)mn[j]=(uint8_t)bg_get(g,6);
    }
    src->d[(size_t)lr*m->blocks+b]=0.001f+bg_get(g,10)*1e-6f;
    if(m->type==4)src->dmin[(size_t)lr*m->blocks+b]=0.0005f+bg_get(g,10)*5e-7f;
  }
}
#define CHUNK 4096
static Src src_alloc(const Mat*m,int nr){
  Src s;s.u=xalloc((size_t)nr*m->cols);s.sc=xalloc((size_t)nr*m->blocks*16);
  s.mn=m->type==4?xalloc((size_t)nr*m->blocks*8):NULL;
  s.d=xalloc((size_t)nr*m->blocks*4);s.dmin=m->type==4?xalloc((size_t)nr*m->blocks*4):NULL;
  return s;
}
static void src_free(Src*s){free(s->u);free(s->sc);free(s->mn);free(s->d);free(s->dmin);}

// ---- row-lane layout (s200 / engine-v17 repack) ----
static void build_rl(Mat*m){
  int blocks=m->blocks;
  if(m->type==4){
    int groups=m->rows/64; size_t gb=(size_t)groups*blocks;
    m->rl_u=xalloc(gb*256*32);m->rl_sc=xalloc(gb*8*64);m->rl_mn=xalloc(gb*8*64);
    m->rl_d=xalloc(gb*64*4);m->rl_dmin=xalloc(gb*64*4);
    m->bytes_rl=gb*(256*32+8*64*2+64*8);
  }else{
    int groups=m->rows/32; size_t gb=(size_t)groups*blocks;
    m->rl_u=xalloc(gb*256*32);m->rl_sc=xalloc(gb*16*32);
    m->rl_d=xalloc(gb*32*4);
    m->bytes_rl=gb*(256*32+16*32+32*4);
  }
  BitGen g={m->seed,0,0};
  for(int r0=0;r0<m->rows;r0+=CHUNK){
    int nr=m->rows-r0<CHUNK?m->rows-r0:CHUNK;
    Src src=src_alloc(m,nr);gen_chunk(m,nr,&g,&src);
    if(m->type==4){
      for(int g64=r0/64;g64<(r0+nr)/64;g64++)for(int b=0;b<blocks;b++){
        size_t gb=(size_t)g64*blocks+b;
        for(int j=0;j<8;j++)for(int k=0;k<32;k++)for(int p=0;p<32;p++){
          int re=g64*64+2*p-r0,ro=re+1,kk=b*256+j*32+k;
          m->rl_u[(gb*256+j*32+k)*32+p]=(uint8_t)(src.u[(size_t)re*m->cols+kk]|(src.u[(size_t)ro*m->cols+kk]<<4));
        }
        for(int j=0;j<8;j++)for(int ml=0;ml<64;ml++){
          int row=g64*64+(ml>=32?2*(ml-32)+1:2*ml)-r0;
          m->rl_sc[(gb*8+j)*64+ml]=src.sc[((size_t)row*blocks+b)*16+j];
          m->rl_mn[(gb*8+j)*64+ml]=src.mn[((size_t)row*blocks+b)*8+j];
        }
        for(int ml=0;ml<64;ml++){
          int row=g64*64+(ml>=32?2*(ml-32)+1:2*ml)-r0;
          m->rl_d[gb*64+ml]=src.d[(size_t)row*blocks+b];
          m->rl_dmin[gb*64+ml]=src.dmin[(size_t)row*blocks+b];
        }
      }
    }else{
      for(int g32=r0/32;g32<(r0+nr)/32;g32++)for(int b=0;b<blocks;b++){
        size_t gb=(size_t)g32*blocks+b;
        for(int j=0;j<16;j++)for(int k=0;k<16;k++)for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_u[(gb*256+j*16+k)*32+lane]=(uint8_t)(src.u[(size_t)row*m->cols+b*256+j*16+k]-32);
        }
        for(int j=0;j<16;j++)for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_sc[(gb*16+j)*32+lane]=src.sc[((size_t)row*blocks+b)*16+j];
        }
        for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_d[gb*32+lane]=src.d[(size_t)row*blocks+b];
        }
      }
    }
    src_free(&src);
  }
}
static void free_rl(Mat*m){free(m->rl_u);free(m->rl_sc);free(m->rl_mn);free(m->rl_d);free(m->rl_dmin);
  m->rl_u=m->rl_sc=m->rl_mn=NULL;m->rl_d=m->rl_dmin=NULL;}

// ---- VNNI layout ----
static void build_vn_form(Mat*m,int form){
  // form 0: unpacked u8 W; 1: Q4 nibble W (Q6 u8); 2: both
  int blocks=m->blocks,J=m->type==4?8:16,groups=m->rows/16;
  size_t gb=(size_t)groups*blocks;
  m->vn_w=(form!=1||m->type==6)?xalloc((size_t)m->rows*m->cols):NULL;
  m->vn_w4n=(form!=0&&m->type==4)?xalloc((size_t)m->rows*m->cols/2):NULL;
  m->vn_sc=xalloc(gb*J*16);
  m->vn_mn=m->type==4?xalloc(gb*8*16):NULL;
  m->vn_d=xalloc(gb*16*4);
  m->vn_dmin=m->type==4?xalloc(gb*16*4):NULL;
  m->bytes_vn=(size_t)m->rows*m->cols+gb*(J*16+(m->type==4?8*16:0)+64+(m->type==4?64:0));
  m->bytes_vn_nib=m->bytes_vn-(m->type==4?(size_t)m->rows*m->cols/2:0);
  BitGen g={m->seed,0,0};
  for(int r0=0;r0<m->rows;r0+=CHUNK){
    int nr=m->rows-r0<CHUNK?m->rows-r0:CHUNK;
    Src src=src_alloc(m,nr);gen_chunk(m,nr,&g,&src);
    for(int g16=r0/16;g16<(r0+nr)/16;g16++)for(int b=0;b<blocks;b++){
      size_t gbb=(size_t)g16*blocks+b;
      if(m->vn_w)for(int gc=0;gc<64;gc++)for(int lane=0;lane<16;lane++){
        int row=g16*16+lane-r0;
        memcpy(m->vn_w+((gbb*64+gc)*64)+lane*4,src.u+(size_t)row*m->cols+b*256+gc*4,4);
      }
      if(m->vn_w4n)for(int gcp=0;gcp<32;gcp++)for(int lane=0;lane<16;lane++){
        int row=g16*16+lane-r0;
        const uint8_t*u=src.u+(size_t)row*m->cols+b*256+gcp*8;
        uint8_t*dst=m->vn_w4n+((gbb*32+gcp)*64)+lane*4;
        for(int kk=0;kk<4;kk++)dst[kk]=(uint8_t)(u[kk]|(u[4+kk]<<4));
      }
      for(int j=0;j<J;j++)for(int lane=0;lane<16;lane++){
        int row=g16*16+lane-r0;
        m->vn_sc[(gbb*J+j)*16+lane]=src.sc[((size_t)row*blocks+b)*16+j];
        if(m->type==4)m->vn_mn[(gbb*8+j)*16+lane]=src.mn[((size_t)row*blocks+b)*8+j];
      }
      for(int lane=0;lane<16;lane++){
        int row=g16*16+lane-r0;
        m->vn_d[gbb*16+lane]=src.d[(size_t)row*blocks+b];
        if(m->type==4)m->vn_dmin[gbb*16+lane]=src.dmin[(size_t)row*blocks+b];
      }
    }
    src_free(&src);
  }
}
static void free_vn(Mat*m){free(m->vn_w);free(m->vn_w4n);free(m->vn_sc);free(m->vn_mn);free(m->vn_d);free(m->vn_dmin);
  m->vn_w=m->vn_w4n=m->vn_sc=m->vn_mn=NULL;m->vn_d=m->vn_dmin=NULL;}
static void build_vn(Mat*m){build_vn_form(m,0);}

// ---- row-lane decode kernel N=1 (adapted from s200 verify_bench.c) ----
__attribute__((target("avx2,fma"))) static inline __m256i widen_lo(__m256i v){return _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));}
__attribute__((target("avx2,fma"))) static inline __m256i widen_hi(__m256i v){return _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v,1));}

__attribute__((target("avx2,fma"))) static void run_rl_q4(const Mat*m,int t){
  const __m256i mask=_mm256_set1_epi8(0x0f);
  int groups=m->rows/64;
  for(int g=0;g<groups;g++){
    __m256 oe[4],oo[4];
    for(int q=0;q<4;q++){oe[q]=_mm256_setzero_ps();oo[q]=_mm256_setzero_ps();}
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i se[4],so[4],me[4],mo[4];
      for(int q=0;q<4;q++){se[q]=so[q]=me[q]=mo[q]=_mm256_setzero_si256();}
      for(int j=0;j<8;j++){
        __m256i ae[2],be[2],ao[2],bo[2];
        for(int h=0;h<2;h++){ae[h]=be[h]=ao[h]=bo[h]=_mm256_setzero_si256();}
        for(int k=0;k<32;k++){
          __m256i bytes=_mm256_loadu_si256((const __m256i*)(m->rl_u+(gb*256+j*32+k)*32));
          __m256i lo=_mm256_and_si256(bytes,mask);
          __m256i hi=_mm256_and_si256(_mm256_srli_epi16(bytes,4),mask);
          __m256i ue[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo,1))};
          __m256i uo[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi,1))};
          __m256i q=_mm256_set1_epi16(acts[t][b].qs[j*32+k]);
          if(k<16)for(int h=0;h<2;h++){
            ae[h]=_mm256_add_epi16(ae[h],_mm256_mullo_epi16(ue[h],q));
            ao[h]=_mm256_add_epi16(ao[h],_mm256_mullo_epi16(uo[h],q));
          }else for(int h=0;h<2;h++){
            be[h]=_mm256_add_epi16(be[h],_mm256_mullo_epi16(ue[h],q));
            bo[h]=_mm256_add_epi16(bo[h],_mm256_mullo_epi16(uo[h],q));
          }
        }
        const uint8_t*sc=m->rl_sc+(gb*8+j)*64,*mn=m->rl_mn+(gb*8+j)*64;
        __m256i sce[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        __m256i sco[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+48)))};
        __m256i mne[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)mn)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+16)))};
        __m256i mno[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+48)))};
        __m256i bs=_mm256_set1_epi32(bsum4[t][b][j]);
        for(int h=0;h<2;h++){
          __m256i sum_e[2]={_mm256_add_epi32(widen_lo(ae[h]),widen_lo(be[h])),
                            _mm256_add_epi32(widen_hi(ae[h]),widen_hi(be[h]))};
          __m256i sum_o[2]={_mm256_add_epi32(widen_lo(ao[h]),widen_lo(bo[h])),
                            _mm256_add_epi32(widen_hi(ao[h]),widen_hi(bo[h]))};
          __m256i sc_e[2]={widen_lo(sce[h]),widen_hi(sce[h])};
          __m256i sc_o[2]={widen_lo(sco[h]),widen_hi(sco[h])};
          __m256i mn_e[2]={widen_lo(mne[h]),widen_hi(mne[h])};
          __m256i mn_o[2]={widen_lo(mno[h]),widen_hi(mno[h])};
          for(int qq=0;qq<2;qq++){int q=h*2+qq;
            se[q]=_mm256_add_epi32(se[q],_mm256_mullo_epi32(sum_e[qq],sc_e[qq]));
            so[q]=_mm256_add_epi32(so[q],_mm256_mullo_epi32(sum_o[qq],sc_o[qq]));
            me[q]=_mm256_add_epi32(me[q],_mm256_mullo_epi32(mn_e[qq],bs));
            mo[q]=_mm256_add_epi32(mo[q],_mm256_mullo_epi32(mn_o[qq],bs));
          }
        }
      }
      const float*dp=m->rl_d+gb*64,*dmp=m->rl_dmin+gb*64;
      __m256 ad=_mm256_set1_ps(acts[t][b].d);
      for(int q=0;q<4;q++){
        __m256 de=_mm256_loadu_ps(dp+q*8),doe=_mm256_loadu_ps(dp+32+q*8);
        __m256 dme=_mm256_loadu_ps(dmp+q*8),dmo=_mm256_loadu_ps(dmp+32+q*8);
        oe[q]=_mm256_add_ps(oe[q],_mm256_mul_ps(ad,_mm256_sub_ps(
          _mm256_mul_ps(de,_mm256_cvtepi32_ps(se[q])),
          _mm256_mul_ps(dme,_mm256_cvtepi32_ps(me[q])))));
        oo[q]=_mm256_add_ps(oo[q],_mm256_mul_ps(ad,_mm256_sub_ps(
          _mm256_mul_ps(doe,_mm256_cvtepi32_ps(so[q])),
          _mm256_mul_ps(dmo,_mm256_cvtepi32_ps(mo[q])))));
      }
    }
    float ev[32],ov[32];
    for(int q=0;q<4;q++){_mm256_storeu_ps(ev+q*8,oe[q]);_mm256_storeu_ps(ov+q*8,oo[q]);}
    float*out=m->out+(size_t)t*m->rows+g*64;
    for(int p=0;p<32;p++){out[2*p]=ev[p];out[2*p+1]=ov[p];}
  }
}

__attribute__((target("avx2,fma"))) static void run_rl_q6(const Mat*m,int t){
  int groups=m->rows/32;
  for(int g=0;g<groups;g++){
    __m256 out[4];
    for(int q=0;q<4;q++)out[q]=_mm256_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i tt[4];
      for(int q=0;q<4;q++)tt[q]=_mm256_setzero_si256();
      for(int j=0;j<16;j++){
        __m256i a[2],bb[2];
        for(int h=0;h<2;h++){a[h]=bb[h]=_mm256_setzero_si256();}
        for(int k=0;k<16;k++){
          const int8_t*cp=(const int8_t*)(m->rl_u+(gb*256+j*16+k)*32);
          __m256i c[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)cp)),
                        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(cp+16)))};
          __m256i q=_mm256_set1_epi16(acts[t][b].qs[j*16+k]);
          if(k<8)for(int h=0;h<2;h++)a[h]=_mm256_add_epi16(a[h],_mm256_mullo_epi16(c[h],q));
          else for(int h=0;h<2;h++)bb[h]=_mm256_add_epi16(bb[h],_mm256_mullo_epi16(c[h],q));
        }
        const int8_t*sc=(const int8_t*)(m->rl_sc+(gb*16+j)*32);
        __m256i s[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        for(int h=0;h<2;h++){
          __m256i sum[2]={_mm256_add_epi32(widen_lo(a[h]),widen_lo(bb[h])),
                          _mm256_add_epi32(widen_hi(a[h]),widen_hi(bb[h]))};
          __m256i scq[2]={widen_lo(s[h]),widen_hi(s[h])};
          for(int qq=0;qq<2;qq++){int q=h*2+qq;
            tt[q]=_mm256_add_epi32(tt[q],_mm256_mullo_epi32(sum[qq],scq[qq]));
          }
        }
      }
      const float*dp=m->rl_d+gb*32;
      __m256 ad=_mm256_set1_ps(acts[t][b].d);
      for(int q=0;q<4;q++)
        out[q]=_mm256_add_ps(out[q],_mm256_mul_ps(ad,
          _mm256_mul_ps(_mm256_loadu_ps(dp+q*8),_mm256_cvtepi32_ps(tt[q]))));
    }
    float*outp=m->out+(size_t)t*m->rows+g*32;
    for(int q=0;q<4;q++)_mm256_storeu_ps(outp+q*8,out[q]);
  }
}
static void run_rl(const Mat*m,int t){if(m->type==4)run_rl_q4(m,t);else run_rl_q6(m,t);}

// ---- VNNI kernels: lane=row, NT tokens share each weight load ----
__attribute__((target("avx2,fma,avxvnni"),always_inline))
static inline void run_vn256_impl(const Mat*m,const int TYPE,const int NT,const int base){
  const int J=TYPE==4?8:16,C=TYPE==4?8:4,groups=m->rows/16;
  for(int g16=0;g16<groups;g16++)for(int sub=0;sub<2;sub++){
    int rowbase=g16*16+sub*8;
    __m256 outv[MAXN];
    for(int lt=0;lt<NT;lt++)outv[lt]=_mm256_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g16*m->blocks+b;
      __m256i S[MAXN],M[MAXN];
      for(int lt=0;lt<NT;lt++){S[lt]=_mm256_setzero_si256();M[lt]=_mm256_setzero_si256();}
      for(int j=0;j<J;j++){
        __m256i acc[MAXN];
        for(int lt=0;lt<NT;lt++)acc[lt]=_mm256_setzero_si256();
        for(int chunk=0;chunk<C;chunk++){
          int gc=j*C+chunk;
          __m256i W=_mm256_loadu_si256((const __m256i*)(m->vn_w+((gb*64+gc)*64)+sub*32));
          for(int lt=0;lt<NT;lt++)
            acc[lt]=_mm256_dpbusd_epi32(acc[lt],W,
              _mm256_loadu_si256((const __m256i*)Ab[base+lt][b][gc]));
        }
        __m256i scale=TYPE==4
          ?_mm256_cvtepu8_epi32(_mm_loadu_si64(m->vn_sc+(gb*J+j)*16+sub*8))
          :_mm256_cvtepi8_epi32(_mm_loadu_si64(m->vn_sc+(gb*J+j)*16+sub*8));
        if(TYPE==4){
          __m256i minv=_mm256_cvtepu8_epi32(_mm_loadu_si64(m->vn_mn+(gb*8+j)*16+sub*8));
          for(int lt=0;lt<NT;lt++){
            S[lt]=_mm256_add_epi32(S[lt],_mm256_mullo_epi32(scale,acc[lt]));
            M[lt]=_mm256_add_epi32(M[lt],_mm256_mullo_epi32(minv,
              _mm256_set1_epi32(bsum4[base+lt][b][j])));
          }
        }else{
          for(int lt=0;lt<NT;lt++)
            S[lt]=_mm256_add_epi32(S[lt],_mm256_mullo_epi32(scale,
              _mm256_sub_epi32(acc[lt],_mm256_set1_epi32(32*bsum6[base+lt][b][j]))));
        }
      }
      __m256 dvec=_mm256_loadu_ps(m->vn_d+gb*16+sub*8);
      __m256 dminvec=TYPE==4?_mm256_loadu_ps(m->vn_dmin+gb*16+sub*8):_mm256_setzero_ps();
      for(int lt=0;lt<NT;lt++){
        __m256 ad=_mm256_set1_ps(acts[base+lt][b].d);
        __m256 term=TYPE==4
          ?_mm256_sub_ps(_mm256_mul_ps(dvec,_mm256_cvtepi32_ps(S[lt])),
                         _mm256_mul_ps(dminvec,_mm256_cvtepi32_ps(M[lt])))
          :_mm256_mul_ps(dvec,_mm256_cvtepi32_ps(S[lt]));
        outv[lt]=_mm256_add_ps(outv[lt],_mm256_mul_ps(ad,term));
      }
    }
    for(int lt=0;lt<NT;lt++)
      _mm256_storeu_ps(m->out+(size_t)(base+lt)*m->rows+rowbase,outv[lt]);
  }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"),always_inline))
static inline void run_vn512_impl(const Mat*m,const int TYPE,const int NT,const int base){
  const int J=TYPE==4?8:16,C=TYPE==4?8:4,groups=m->rows/16;
  for(int g16=0;g16<groups;g16++){
    int rowbase=g16*16;
    __m512 outv[MAXN];
    for(int lt=0;lt<NT;lt++)outv[lt]=_mm512_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g16*m->blocks+b;
      __m512i S[MAXN],M[MAXN];
      for(int lt=0;lt<NT;lt++){S[lt]=_mm512_setzero_si512();M[lt]=_mm512_setzero_si512();}
      for(int j=0;j<J;j++){
        __m512i acc[MAXN];
        for(int lt=0;lt<NT;lt++)acc[lt]=_mm512_setzero_si512();
        for(int chunk=0;chunk<C;chunk++){
          int gc=j*C+chunk;
          __m512i W=_mm512_loadu_si512(m->vn_w+((gb*64+gc)*64));
          for(int lt=0;lt<NT;lt++)
            acc[lt]=_mm512_dpbusd_epi32(acc[lt],W,
              _mm512_loadu_si512(Ab[base+lt][b][gc]));
        }
        __m512i scale=TYPE==4
          ?_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->vn_sc+(gb*J+j)*16)))
          :_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(m->vn_sc+(gb*J+j)*16)));
        if(TYPE==4){
          __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->vn_mn+(gb*8+j)*16)));
          for(int lt=0;lt<NT;lt++){
            S[lt]=_mm512_add_epi32(S[lt],_mm512_mullo_epi32(scale,acc[lt]));
            M[lt]=_mm512_add_epi32(M[lt],_mm512_mullo_epi32(minv,
              _mm512_set1_epi32(bsum4[base+lt][b][j])));
          }
        }else{
          for(int lt=0;lt<NT;lt++)
            S[lt]=_mm512_add_epi32(S[lt],_mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc[lt],_mm512_set1_epi32(32*bsum6[base+lt][b][j]))));
        }
      }
      __m512 dvec=_mm512_loadu_ps(m->vn_d+gb*16);
      __m512 dminvec=TYPE==4?_mm512_loadu_ps(m->vn_dmin+gb*16):_mm512_setzero_ps();
      for(int lt=0;lt<NT;lt++){
        __m512 ad=_mm512_set1_ps(acts[base+lt][b].d);
        __m512 term=TYPE==4
          ?_mm512_sub_ps(_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S[lt])),
                         _mm512_mul_ps(dminvec,_mm512_cvtepi32_ps(M[lt])))
          :_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S[lt]));
        outv[lt]=_mm512_add_ps(outv[lt],_mm512_mul_ps(ad,term));
      }
    }
    for(int lt=0;lt<NT;lt++)
      _mm512_storeu_ps(m->out+(size_t)(base+lt)*m->rows+rowbase,outv[lt]);
  }
}
// Q4 nibble-packed 512 kernel: W byte = u[k] | u[k+4]<<4 per lane,
// expand lo/hi on the fly (shared across tokens), -29% stream bytes.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void vn512nib_q4(const Mat*m){
  const int groups=m->rows/16;
  const __m512i mask=_mm512_set1_epi8(0x0f);
  for(int g16=0;g16<groups;g16++){
    __m512 outv[MAXN];
    for(int lt=0;lt<MAXN;lt++)outv[lt]=_mm512_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g16*m->blocks+b;
      __m512i S[MAXN],M[MAXN];
      for(int lt=0;lt<MAXN;lt++){S[lt]=_mm512_setzero_si512();M[lt]=_mm512_setzero_si512();}
      for(int j=0;j<8;j++){
        __m512i acc[MAXN];
        for(int lt=0;lt<MAXN;lt++)acc[lt]=_mm512_setzero_si512();
        for(int p=0;p<4;p++){
          int gc=j*8+2*p;
          const uint8_t*wp=m->vn_w4n+((gb*32+j*4+p)*64);
          _mm_prefetch((const char*)wp+1024,_MM_HINT_T0);
          __m512i Wp=_mm512_loadu_si512(wp);
          __m512i lo=_mm512_and_si512(Wp,mask);
          __m512i hi=_mm512_and_si512(_mm512_srli_epi16(Wp,4),mask);
          for(int lt=0;lt<MAXN;lt++){
            acc[lt]=_mm512_dpbusd_epi32(acc[lt],lo,_mm512_loadu_si512(Ab[lt][b][gc]));
            acc[lt]=_mm512_dpbusd_epi32(acc[lt],hi,_mm512_loadu_si512(Ab[lt][b][gc+1]));
          }
        }
        __m512i scale=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->vn_sc+(gb*8+j)*16)));
        __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->vn_mn+(gb*8+j)*16)));
        for(int lt=0;lt<MAXN;lt++){
          S[lt]=_mm512_add_epi32(S[lt],_mm512_mullo_epi32(scale,acc[lt]));
          M[lt]=_mm512_add_epi32(M[lt],_mm512_mullo_epi32(minv,_mm512_set1_epi32(bsum4[lt][b][j])));
        }
      }
      __m512 dvec=_mm512_loadu_ps(m->vn_d+gb*16);
      __m512 dminvec=_mm512_loadu_ps(m->vn_dmin+gb*16);
      for(int lt=0;lt<MAXN;lt++){
        __m512 ad=_mm512_set1_ps(acts[lt][b].d);
        __m512 term=_mm512_sub_ps(_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S[lt])),
                                  _mm512_mul_ps(dminvec,_mm512_cvtepi32_ps(M[lt])));
        outv[lt]=_mm512_add_ps(outv[lt],_mm512_mul_ps(ad,term));
      }
    }
    for(int lt=0;lt<MAXN;lt++)
      _mm512_storeu_ps(m->out+(size_t)lt*m->rows+g16*16,outv[lt]);
  }
}
// variant ids
enum{V_RL1=0,V_VN256_5,V_VN512_5,V_VN512NIB_5,V_VN256_1,V_VN512_1,NVAR};
static const char*var_name[NVAR]={"rowlane1","vnni256_N5","vnni512_N5","vnni512nib_N5","vnni256_N1","vnni512_N1"};
__attribute__((target("avx2,fma,avxvnni"))) static void vn256_5(const Mat*m){
  // 3+2 token split: register file is 16 ymm
  if(m->type==4){run_vn256_impl(m,4,3,0);run_vn256_impl(m,4,2,3);}
  else{run_vn256_impl(m,6,3,0);run_vn256_impl(m,6,2,3);}
}
__attribute__((target("avx2,fma,avxvnni"))) static void vn256_1(const Mat*m){
  if(m->type==4)run_vn256_impl(m,4,1,0);else run_vn256_impl(m,6,1,0);
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))) static void vn512_5(const Mat*m){
  if(m->type==4)run_vn512_impl(m,4,5,0);else run_vn512_impl(m,6,5,0);
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))) static void vn512_1(const Mat*m){
  if(m->type==4)run_vn512_impl(m,4,1,0);else run_vn512_impl(m,6,1,0);
}
static void run_var_mat(int v,const Mat*m){
  switch(v){
    case V_RL1: run_rl(m,0); break;
    case V_VN256_5: vn256_5(m); break;
    case V_VN512_5: vn512_5(m); break;
    case V_VN512NIB_5: if(m->type==4)vn512nib_q4(m);else vn512_5(m); break;
    case V_VN256_1: vn256_1(m); break;
    case V_VN512_1: vn512_1(m); break;
  }
}

// scalar oracle from logical source (small mats)
static float oracle(const Mat*m,const Src*src,int row,int t){
  float out=0;
  for(int b=0;b<m->blocks;b++){
    const uint8_t*u=src->u+(size_t)row*m->cols+b*256;
    const uint8_t*sc=src->sc+((size_t)row*m->blocks+b)*16;
    if(m->type==4){
      const uint8_t*mn=src->mn+((size_t)row*m->blocks+b)*8;
      int32_t S=0,M=0;
      for(int j=0;j<8;j++){
        int32_t acc=0;
        for(int k=0;k<32;k++)acc+=u[j*32+k]*acts[t][b].qs[j*32+k];
        S+=acc*sc[j]; M+=(int32_t)mn[j]*bsum4[t][b][j];
      }
      out+=acts[t][b].d*(src->d[(size_t)row*m->blocks+b]*(float)S
                        -src->dmin[(size_t)row*m->blocks+b]*(float)M);
    }else{
      int32_t T=0;
      for(int j=0;j<16;j++){
        int32_t acc=0;
        for(int k=0;k<16;k++)acc+=(u[j*16+k]-32)*acts[t][b].qs[j*16+k];
        T+=acc*(int8_t)sc[j];
      }
      out+=acts[t][b].d*(src->d[(size_t)row*m->blocks+b]*(float)T);
    }
  }
  return out;
}

static void init_mat(Mat*m,int type,int rows,int cols,const char*name,int count,uint64_t seed){
  memset(m,0,sizeof *m);
  m->type=type;m->rows=rows;m->cols=cols;m->blocks=cols/256;m->name=name;m->count=count;
  m->seed=seed;m->elem=(long long)rows*cols;
  m->out=xalloc((size_t)MAXN*rows*4);m->ref=xalloc((size_t)MAXN*rows*4);
}
static int cmp_d(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y?1:0;}

int main(int argc,char**argv){
  int rounds=argc>1?atoi(argv[1]):5;
  int focus=argc>2&&!strcmp(argv[2],"focus"); // skip 256 variants (decisively failed, runs1-3)
  if(rounds<1||rounds>16){fprintf(stderr,"rounds 1..16\n");return 2;}
  __builtin_cpu_init();
  if(!__builtin_cpu_supports("avxvnni")||!__builtin_cpu_supports("avx512vnni")){
    printf("FAIL: avxvnni/avx512vnni not supported on this CPU\n");return 1;
  }
  char la[128];loadavg(la,sizeof la);
  printf("s232 vnni verify spike [VM t1] loadavg_start=%s focus=%d\n",la,focus);
  // activations, same ranges as s200
  uint64_t rs=0x2325eed1234567ULL;
  for(int t=0;t<MAXN;t++)for(int b=0;b<12;b++){
    for(int k=0;k<256;k++){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;acts[t][b].qs[k]=(int8_t)((int)((rs>>32)%255)-127);}
    for(int j=0;j<16;j++){int s=0;for(int k=0;k<16;k++)s+=acts[t][b].qs[j*16+k];acts[t][b].bsums[j]=s;bsum6[t][b][j]=s;}
    for(int j=0;j<8;j++)bsum4[t][b][j]=acts[t][b].bsums[2*j]+acts[t][b].bsums[2*j+1];
    acts[t][b].d=0.01f+((rs>>32)&1023)*1e-5f;
    for(int gc=0;gc<64;gc++)for(int lane=0;lane<16;lane++)
      memcpy(Ab[t][b][gc]+lane*4,&acts[t][b].qs[gc*4],4);
  }
  // correctness: small mats vs scalar oracle, all tokens, bitwise
  {
    Mat q4,q6;
    init_mat(&q4,4,128,512,"oracle_q4",1,0x2320001ULL);
    init_mat(&q6,6,64,512,"oracle_q6",1,0x2320002ULL);
    Mat*sm[2]={&q4,&q6};
    long bad=0;
    for(int i=0;i<2;i++){
      Mat*m=sm[i];
      Src src=src_alloc(m,m->rows);BitGen g={m->seed,0,0};gen_chunk(m,m->rows,&g,&src);
      build_rl(m);build_vn_form(m,2);
      // row-lane per token into ref
      for(int t=0;t<MAXN;t++){run_rl(m,t);memcpy(m->ref+(size_t)t*m->rows,m->out+(size_t)t*m->rows,(size_t)m->rows*4);}
      const int vars[4]={V_VN256_5,V_VN512_5,V_VN512NIB_5,V_VN256_1};
      for(int vi=0;vi<4;vi++){
        memset(m->out,0xA5,(size_t)MAXN*m->rows*4);
        run_var_mat(vars[vi],m);
        int ntok=vars[vi]==V_VN256_1?1:MAXN;
        for(int t=0;t<ntok;t++)for(int r=0;r<m->rows;r++){
          float o=oracle(m,&src,r,t);
          if(memcmp(&o,&m->out[(size_t)t*m->rows+r],4)||memcmp(&o,&m->ref[(size_t)t*m->rows+r],4)){
            if(bad<5)printf("bad %s var=%s t=%d r=%d oracle=%f got=%f ref=%f\n",
              m->name,var_name[vars[vi]],t,r,o,m->out[(size_t)t*m->rows+r],m->ref[(size_t)t*m->rows+r]);
            bad++;
          }
        }
      }
      src_free(&src);free_rl(m);free_vn(m);free(m->out);free(m->ref);
    }
    printf("oracle bad=%ld (Q4 128x512 + Q6 64x512, %d tokens, vnni256/vnni512/vnni512nib/rowlane bitwise)\n",bad,MAXN);
    if(bad)return 1;
  }
  // aggregate decode-step matvec set (s200 shapes/counts)
  struct{int type,rows,cols,count;const char*name;} defs[]={
    {4,2048,1024,28,"q"},{4,1024,1024,28,"k"},
    {4,1024,1024,14,"v_q4"},{6,1024,1024,14,"v_q6"},
    {4,1024,2048,28,"wo"},{4,3072,1024,28,"gate"},{4,3072,1024,28,"up"},
    {4,1024,3072,14,"down_q4"},{6,1024,3072,14,"down_q6"},
    {6,151936,1024,1,"logits"}};
  for(unsigned i=0;i<sizeof defs/sizeof defs[0];i++){
    init_mat(&mats[nmats],defs[i].type,defs[i].rows,defs[i].cols,defs[i].name,defs[i].count,
             0x2321000ULL+i*0x9E3779B97F4A7C15ULL);
    nmats++;
  }
  long long elem=0;size_t bytes_rl=0,bytes_vn=0,bytes_vn_nib=0;
  // exactness on aggregate: row-lane refs (5 decode steps), then VNNI
  for(int i=0;i<nmats;i++)build_rl(&mats[i]);
  for(int i=0;i<nmats;i++){
    Mat*m=&mats[i];elem+=m->elem*m->count;bytes_rl+=m->bytes_rl*m->count;
    for(int t=0;t<MAXN;t++){run_rl(m,t);memcpy(m->ref+(size_t)t*m->rows,m->out+(size_t)t*m->rows,(size_t)m->rows*4);}
  }
  for(int i=0;i<nmats;i++)free_rl(&mats[i]);
  for(int i=0;i<nmats;i++){build_vn(&mats[i]);bytes_vn+=mats[i].bytes_vn*mats[i].count;}
  printf("aggregate elem=%lld rowlane_bytes=%zu (%.1f MB) vnni_bytes=%zu (%.1f MB)\n",
         elem,bytes_rl,bytes_rl/1e6,bytes_vn,bytes_vn/1e6);
  {
    long bad=0;
    const int vars[2]={V_VN256_5,V_VN512_5};
    for(int vi=0;vi<2;vi++)for(int i=0;i<nmats;i++){
      Mat*m=&mats[i];
      memset(m->out,0xA5,(size_t)MAXN*m->rows*4);
      run_var_mat(vars[vi],m);
      if(memcmp(m->out,m->ref,(size_t)MAXN*m->rows*4)){
        for(int t=0;t<MAXN;t++)for(int r=0;r<m->rows;r++)
          if(memcmp(&m->out[(size_t)t*m->rows+r],&m->ref[(size_t)t*m->rows+r],4))bad++;
        printf("aggregate mismatch var=%s mat=%s\n",var_name[vars[vi]],m->name);
      }
    }
    printf("aggregate vnni-vs-5-decode-steps bad=%ld (all mats, %d tokens, bitwise)\n",bad,MAXN);
    if(bad)return 1;
  }
  for(int i=0;i<nmats;i++)free_vn(&mats[i]);
  {
    for(int i=0;i<nmats;i++){build_vn_form(&mats[i],1);bytes_vn_nib+=mats[i].bytes_vn_nib*mats[i].count;}
    long bad=0;
    for(int i=0;i<nmats;i++){
      Mat*m=&mats[i];
      memset(m->out,0xA5,(size_t)MAXN*m->rows*4);
      run_var_mat(V_VN512NIB_5,m);
      if(memcmp(m->out,m->ref,(size_t)MAXN*m->rows*4))bad++;
    }
    printf("aggregate vnni512nib bytes=%zu (%.1f MB) bad_mats=%ld (bitwise vs 5 decode steps)\n",
           bytes_vn_nib,bytes_vn_nib/1e6,bad);
    if(bad)return 1;
    for(int i=0;i<nmats;i++)free_vn(&mats[i]);
  }

  // bench: paired rounds; aggregate sharded in halves so both
  // layouts fit (~553 MB) and variants interleave back-to-back.
  double times[16][NVAR];
  for(int r=0;r<rounds;r++){
    for(int v=0;v<NVAR;v++)times[r][v]=0;
    for(int shard=0;shard<2;shard++){
      Mat sm[16];int nsm=0;
      for(int i=0;i<nmats;i++){
        sm[nsm]=mats[i];
        if(mats[i].count==1){sm[nsm].rows/=2;sm[nsm].seed^=0x5A17ULL+shard;} // logits rows
        else sm[nsm].count/=2;
        sm[nsm].elem=(long long)sm[nsm].rows*sm[nsm].cols;
        sm[nsm].out=xalloc((size_t)MAXN*sm[nsm].rows*4);sm[nsm].ref=NULL;
        sm[nsm].rl_u=sm[nsm].rl_sc=sm[nsm].rl_mn=NULL;sm[nsm].rl_d=sm[nsm].rl_dmin=NULL;
        sm[nsm].vn_w=sm[nsm].vn_w4n=sm[nsm].vn_sc=sm[nsm].vn_mn=NULL;sm[nsm].vn_d=sm[nsm].vn_dmin=NULL;
        nsm++;
      }
      for(int i=0;i<nsm;i++){build_rl(&sm[i]);build_vn_form(&sm[i],2);}
      // warmup / fault-in both layouts
      for(int i=0;i<nsm;i++)for(int c=0;c<sm[i].count;c++){run_var_mat(V_RL1,&sm[i]);run_var_mat(V_VN512_5,&sm[i]);}
      for(int vi=0;vi<NVAR;vi++){
        int v=(vi+r+shard)%NVAR;
        if(focus&&(v==V_VN256_5||v==V_VN256_1))continue; // times stay 0, summary invalid for 256
        double t0=now_s();
        for(int i=0;i<nsm;i++)for(int c=0;c<sm[i].count;c++)run_var_mat(v,&sm[i]);
        times[r][v]+=now_s()-t0;
      }
      for(int i=0;i<nsm;i++){free_rl(&sm[i]);free_vn(&sm[i]);free(sm[i].out);}
    }
    printf("round %d:",r);
    for(int v=0;v<NVAR;v++)printf(" %s=%.1fms c=%.3f",var_name[v],times[r][v]*1e3,times[r][v]/times[r][V_RL1]);
    printf("\n");fflush(stdout);
  }
  printf("\nsummary [VM t1] paired same-round c=T_var/T_rowlane1, median of %d:\n",rounds);
  double med_c[NVAR],med_t[NVAR];
  for(int v=0;v<NVAR;v++){
    double cs[16],ts[16];
    for(int r=0;r<rounds;r++){cs[r]=times[r][v]/times[r][V_RL1];ts[r]=times[r][v];}
    qsort(cs,rounds,8,cmp_d);qsort(ts,rounds,8,cmp_d);
    med_c[v]=cs[rounds/2];med_t[v]=ts[rounds/2];
    int N=(v==V_VN256_5||v==V_VN512_5||v==V_VN512NIB_5)?5:1;
    size_t bytes=v==V_RL1?bytes_rl:(v==V_VN512NIB_5?bytes_vn_nib:bytes_vn);
    if(med_t[v]==0){printf("%s skipped (focus)\n",var_name[v]);continue;}
    printf("%s N=%d med=%.1fms c_matvec=%.3f [%.3f..%.3f] Gelem/s=%.1f GB/s=%.1f c_step_est=%.3f\n",
      var_name[v],N,med_t[v]*1e3,med_c[v],cs[0],cs[rounds-1],
      N*(double)elem/med_t[v]/1e9,(double)bytes/med_t[v]/1e9,
      0.857*med_c[v]+0.143*N);
  }
  int best=-1;
  const int n5vars[3]={V_VN256_5,V_VN512_5,V_VN512NIB_5};
  for(int i=0;i<3;i++)if(med_c[n5vars[i]]>0&&(best<0||med_c[n5vars[i]]<med_c[best]))best=n5vars[i];
  double cstep=0.857*med_c[best]+0.143*5;
  printf("gate c(k=4)=c_step_est(best=%s,N=5)=%.3f <=2.2 ? %s (c_matvec med=%.3f, need c_matvec<=%.3f)\n",
    var_name[best],cstep,cstep<=2.2?"PASS":"FAIL",med_c[best],(2.2-0.143*5)/0.857);
  if(med_t[V_VN256_1]>0)
    printf("info c vs vnni N1: vnni256 %.3f vnni512 %.3f (matvec only)\n",
      med_t[V_VN256_5]/med_t[V_VN256_1],med_t[V_VN512_5]/med_t[V_VN512_1]);
  else
    printf("info c vs vnni512 N1: %.3f (matvec only)\n",med_t[V_VN512_5]/med_t[V_VN512_1]);
  double s=0;for(int i=0;i<nmats;i++)s+=mats[i].out[0]+mats[i].ref[mats[i].rows-1];
  loadavg(la,sizeof la);
  printf("sink=%f loadavg_end=%s\n",s,la);
  return 0;
}
