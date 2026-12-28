// s461: Q6_K prefill epilogue (8 rows x 32 tokens, B blocks)
// variants A base / B hoist / C fma / D reassoc / E regacc.
// AVX2+FMA only (no VNNI). Exactness vs A + paired timing.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define ROWS 8
#define TOK 32
#define B 12
static int32_t T[B][ROWS][TOK] __attribute__((aligned(32)));
static float DV[B][TOK] __attribute__((aligned(32)));
static float DS[B][ROWS];
static float OUT0[ROWS][TOK] __attribute__((aligned(32)));
static float OUT[ROWS][TOK] __attribute__((aligned(32)));
static float REF[ROWS][TOK] __attribute__((aligned(32)));

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void){ rng_state^=rng_state<<13; rng_state^=rng_state>>7; rng_state^=rng_state<<17; return rng_state; }
static float frand(float lo,float hi){ return lo+(hi-lo)*((rnd()>>40)*(1.0f/16777216.0f)); }

static void fill(int adversarial){
  for(int b=0;b<B;b++){
    for(int i=0;i<ROWS;i++){
      DS[b][i]= adversarial? frand(-100.f,100.f)*powf(10.f,(int)(rnd()%9)-6)
                           : frand(0.0002f,0.002f);
      for(int t=0;t<TOK;t++)
        T[b][i][t]= adversarial? (int32_t)(rnd()%260000001ULL)-130000000
                                : (int32_t)(rnd()%400001ULL)-200000;
    }
    for(int t=0;t<TOK;t++)
      DV[b][t]= adversarial? frand(-100.f,100.f)*powf(10.f,(int)(rnd()%9)-6)
                            : frand(0.01f,0.05f);
  }
  for(int i=0;i<ROWS;i++) for(int t=0;t<TOK;t++)
    OUT0[i][t]= adversarial? frand(-1e6f,1e6f) : frand(-2.f,2.f);
}

// A: shipped association, dv reloaded per row (as engine.rt)
static void varA(void){
  memcpy(OUT,OUT0,sizeof OUT);
  for(int b=0;b<B;b++) for(int i=0;i<ROWS;i++) for(int c=0;c<TOK;c+=8){
    __m256 dv=_mm256_load_ps(&DV[b][c]);
    __m256 ov=_mm256_load_ps(&OUT[i][c]);
    __m256 tv=_mm256_cvtepi32_ps(_mm256_load_si256((__m256i*)&T[b][i][c]));
    ov=_mm256_add_ps(ov,_mm256_mul_ps(_mm256_mul_ps(dv,_mm256_set1_ps(DS[b][i])),tv));
    _mm256_store_ps(&OUT[i][c],ov);
  }
}
// B: dv preloaded into regs per block, A loop order
static void varB(void){
  memcpy(OUT,OUT0,sizeof OUT);
  for(int b=0;b<B;b++){
    __m256 dv0=_mm256_load_ps(&DV[b][0]),dv1=_mm256_load_ps(&DV[b][8]),
           dv2=_mm256_load_ps(&DV[b][16]),dv3=_mm256_load_ps(&DV[b][24]);
    __m256 dvs[4]={dv0,dv1,dv2,dv3};
    for(int i=0;i<ROWS;i++) for(int c=0;c<4;c++){
      __m256 ov=_mm256_load_ps(&OUT[i][c*8]);
      __m256 tv=_mm256_cvtepi32_ps(_mm256_load_si256((__m256i*)&T[b][i][c*8]));
      ov=_mm256_add_ps(ov,_mm256_mul_ps(_mm256_mul_ps(dvs[c],_mm256_set1_ps(DS[b][i])),tv));
      _mm256_store_ps(&OUT[i][c*8],ov);
    }
  }
}
// C: fused scale into FMA accumulate, A loop order
static void varC(void){
  memcpy(OUT,OUT0,sizeof OUT);
  for(int b=0;b<B;b++) for(int i=0;i<ROWS;i++) for(int c=0;c<TOK;c+=8){
    __m256 dv=_mm256_load_ps(&DV[b][c]);
    __m256 ov=_mm256_load_ps(&OUT[i][c]);
    __m256 tv=_mm256_cvtepi32_ps(_mm256_load_si256((__m256i*)&T[b][i][c]));
    ov=_mm256_fmadd_ps(_mm256_mul_ps(dv,_mm256_set1_ps(DS[b][i])),tv,ov);
    _mm256_store_ps(&OUT[i][c],ov);
  }
}
// D: reassociated ds*t first, A loop order
static void varD(void){
  memcpy(OUT,OUT0,sizeof OUT);
  for(int b=0;b<B;b++) for(int i=0;i<ROWS;i++) for(int c=0;c<TOK;c+=8){
    __m256 dv=_mm256_load_ps(&DV[b][c]);
    __m256 ov=_mm256_load_ps(&OUT[i][c]);
    __m256 tv=_mm256_cvtepi32_ps(_mm256_load_si256((__m256i*)&T[b][i][c]));
    ov=_mm256_add_ps(ov,_mm256_mul_ps(dv,_mm256_mul_ps(_mm256_set1_ps(DS[b][i]),tv)));
    _mm256_store_ps(&OUT[i][c],ov);
  }
}
// E: register accumulator across blocks, 8-token sub-tile x 8 rows,
// exact association/order as A, out RMW once.
static void varE(void){
  for(int c=0;c<TOK;c+=8){
    __m256 acc[ROWS];
    for(int i=0;i<ROWS;i++) acc[i]=_mm256_load_ps(&OUT0[i][c]);
    for(int b=0;b<B;b++){
      __m256 dv=_mm256_load_ps(&DV[b][c]);
      for(int i=0;i<ROWS;i++){
        __m256 tv=_mm256_cvtepi32_ps(_mm256_load_si256((__m256i*)&T[b][i][c]));
        acc[i]=_mm256_add_ps(acc[i],_mm256_mul_ps(_mm256_mul_ps(dv,_mm256_set1_ps(DS[b][i])),tv));
      }
    }
    for(int i=0;i<ROWS;i++) _mm256_store_ps(&OUT[i][c],acc[i]);
  }
}

typedef void (*fn)(void);
static fn fns[5]={varA,varB,varC,varD,varE};
static const char* names[5]={"A_base","B_hoist","C_fma","D_reassoc","E_regacc"};

static int64_t ulp_diff(float a,float b){
  int32_t ia,ib; memcpy(&ia,&a,4); memcpy(&ib,&b,4);
  int64_t ka= ia<0? (int64_t)INT32_MIN-ia : ia;
  int64_t kb= ib<0? (int64_t)INT32_MIN-ib : ib;
  int64_t d=ka-kb; return d<0?-d:d;
}

static void exactness(const char* tag,int trials,int adversarial){
  long diff[5]={0}; long lanes=0; int64_t maxulp[5]={0}; double maxabs[5]={0};
  for(int tr=0;tr<trials;tr++){
    fill(adversarial);
    varA(); memcpy(REF,OUT,sizeof OUT);
    for(int v=1;v<5;v++){
      fns[v]();
      for(int i=0;i<ROWS;i++) for(int t=0;t<TOK;t++){
        if(memcmp(&OUT[i][t],&REF[i][t],4)){ diff[v]++;
          int64_t u=ulp_diff(OUT[i][t],REF[i][t]); if(u>maxulp[v])maxulp[v]=u;
          double ad=fabs((double)OUT[i][t]-REF[i][t]); if(ad>maxabs[v])maxabs[v]=ad; }
      }
    }
    lanes+=ROWS*TOK;
  }
  printf("exactness %s trials=%d lanes=%ld\n",tag,trials,lanes);
  for(int v=1;v<5;v++)
    printf("  %s diff=%ld (%.2f%%) maxulp=%lld maxabs=%.3g %s\n",names[v],diff[v],
           100.0*diff[v]/lanes,(long long)maxulp[v],maxabs[v],diff[v]?"INEXACT":"BIT-EXACT");
}

static double now_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  return ts.tv_sec*1e9+ts.tv_nsec; }
static int cmpd(const void*a,const void*b){ double x=*(double*)a,y=*(double*)b; return x<y?-1:x>y; }

int main(void){
  exactness("realistic",100,0);
  exactness("adversarial",100,1);
  fill(0);
  const int CHUNK=500, CHUNKS=40, ROUNDS=15; // 20k reps/variant/round, rotated chunks
  double ratio[5][15]; double ns[5][15];
  volatile float sink=0;
  for(int v=0;v<5;v++) for(int r=0;r<200;r++) fns[v](); // warm
  for(int round=0;round<ROUNDS;round++){
    double tot[5]={0};
    for(int ch=0;ch<CHUNKS;ch++) for(int k=0;k<5;k++){
      int v=(k+ch+round)%5;
      double t0=now_ns();
      for(int r=0;r<CHUNK;r++) fns[v]();
      tot[v]+=now_ns()-t0; sink+=OUT[0][0];
    }
    for(int v=0;v<5;v++){ ns[v][round]=tot[v]/(CHUNK*CHUNKS); ratio[v][round]=ns[0][round]/ns[v][round]; }
  }
  printf("timing [VM t1] reps=%d rounds=%d ns per tile(8x32xB%d) median [min..max], paired ratio vs A median [min..max]\n",CHUNK*CHUNKS,ROUNDS,B);
  for(int v=0;v<5;v++){
    double s[15],q[15]; memcpy(s,ns[v],sizeof s); memcpy(q,ratio[v],sizeof q);
    qsort(s,15,8,cmpd); qsort(q,15,8,cmpd);
    printf("  %s ns=%.1f [%.1f..%.1f] paired=%.3f [%.3f..%.3f]\n",
           names[v],s[7],s[0],s[14],q[7],q[0],q[14]);
  }
  printf("sink=%f\n",(double)sink);
  return 0;
}
