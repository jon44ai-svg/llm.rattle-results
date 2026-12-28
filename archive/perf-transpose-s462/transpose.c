// s462: blocked transpose/resid price, paired. Same AVX2 8x8 tile
// as perf-prefill5 (mirrors engine transpose8_tile). Exact vs scalar.
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void tile8(const float*out,float*dst,int rows,int T,int r0,int t0,int add){
 __m256 r[8];
 for(int i=0;i<8;i++) r[i]=_mm256_loadu_ps(out+(r0+i)*T+t0);
 __m256 a0=_mm256_unpacklo_ps(r[0],r[1]),a1=_mm256_unpackhi_ps(r[0],r[1]);
 __m256 a2=_mm256_unpacklo_ps(r[2],r[3]),a3=_mm256_unpackhi_ps(r[2],r[3]);
 __m256 a4=_mm256_unpacklo_ps(r[4],r[5]),a5=_mm256_unpackhi_ps(r[4],r[5]);
 __m256 a6=_mm256_unpacklo_ps(r[6],r[7]),a7=_mm256_unpackhi_ps(r[6],r[7]);
 __m256 b0=_mm256_shuffle_ps(a0,a2,0x44),b1=_mm256_shuffle_ps(a0,a2,0xEE);
 __m256 b2=_mm256_shuffle_ps(a1,a3,0x44),b3=_mm256_shuffle_ps(a1,a3,0xEE);
 __m256 b4=_mm256_shuffle_ps(a4,a6,0x44),b5=_mm256_shuffle_ps(a4,a6,0xEE);
 __m256 b6=_mm256_shuffle_ps(a5,a7,0x44),b7=_mm256_shuffle_ps(a5,a7,0xEE);
 __m256 c[8]={_mm256_permute2f128_ps(b0,b4,0x20),_mm256_permute2f128_ps(b1,b5,0x20),
  _mm256_permute2f128_ps(b2,b6,0x20),_mm256_permute2f128_ps(b3,b7,0x20),
  _mm256_permute2f128_ps(b0,b4,0x31),_mm256_permute2f128_ps(b1,b5,0x31),
  _mm256_permute2f128_ps(b2,b6,0x31),_mm256_permute2f128_ps(b3,b7,0x31)};
 for(int k=0;k<8;k++){
  float*p=dst+(t0+k)*rows+r0;
  if(add) _mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),c[k]));
  else _mm256_storeu_ps(p,c[k]);
 }
}
// var: 0 cur t-outer | 1 row-block RB | 2 t-block TB | 3 RB+TB
static void run_var(int var,int RB,int TB,const float*out,float*dst,int rows,int T,int add){
 if(var==0){for(int t0=0;t0<T;t0+=8)for(int r0=0;r0<rows;r0+=8)tile8(out,dst,rows,T,r0,t0,add);}
 else if(var==1){for(int rb=0;rb<rows;rb+=RB)for(int t0=0;t0<T;t0+=8)for(int r0=rb;r0<rb+RB&&r0<rows;r0+=8)tile8(out,dst,rows,T,r0,t0,add);}
 else if(var==2){for(int tb=0;tb<T;tb+=TB)for(int r0=0;r0<rows;r0+=8)for(int t0=tb;t0<tb+TB&&t0<T;t0+=8)tile8(out,dst,rows,T,r0,t0,add);}
 else {for(int rb=0;rb<rows;rb+=RB)for(int tb=0;tb<T;tb+=TB)for(int r0=rb;r0<rb+RB&&r0<rows;r0+=8)for(int t0=tb;t0<tb+TB&&t0<T;t0+=8)tile8(out,dst,rows,T,r0,t0,add);}
}
#define NV 8
static struct{int var,RB,TB;const char*name;} vars[NV]={
 {0,0,0,"cur"},{0,0,0,"curAA"},{1,64,0,"rb64"},{1,128,0,"rb128"},
 {1,256,0,"rb256"},{1,512,0,"rb512"},{2,0,32,"tb32"},{3,128,32,"rb128tb32"}};
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
static double med(double*x,int n){double s[64];memcpy(s,x,8*n);qsort(s,n,8,cmpd);return s[n/2];}
static void report(const char*label,double times[NV][15],int rounds){
 printf("%s us/call median:",label);
 for(int v=0;v<NV;v++)printf(" %s=%.2f",vars[v].name,med(times[v],rounds));
 printf("\n%s paired ratio vs cur median[range]:",label);
 for(int v=1;v<NV;v++){
  double r[15];for(int i=0;i<rounds;i++)r[i]=times[0][i]/times[v][i];
  double s[15];memcpy(s,r,sizeof r);qsort(s,rounds,8,cmpd);
  printf(" %s=%.3f[%.3f..%.3f]",vars[v].name,s[rounds/2],s[0],s[rounds-1]);
 }
 printf("\n");fflush(stdout);
}
int main(){
 const int T=128, ROUNDS=15;
 // per-shape
 int shapes[][2]={{1024,0},{2048,0},{3072,0},{1024,1}};
 for(int s=0;s<4;s++){
  int rows=shapes[s][0],add=shapes[s][1],n=rows*T;
  float*out=malloc(4*n),*dst=malloc(4*n),*ref=malloc(4*n),*base=malloc(4*n);
  srand(42+s);
  for(int i=0;i<n;i++){out[i]=(rand()%2000-1000)*0.001f;base[i]=(rand()%2000-1000)*0.001f;}
  memcpy(ref,base,4*n);
  for(int t=0;t<T;t++)for(int r=0;r<rows;r++){if(add)ref[t*rows+r]+=out[r*T+t];else ref[t*rows+r]=out[r*T+t];}
  for(int v=0;v<NV;v++){
   memcpy(dst,base,4*n);run_var(vars[v].var,vars[v].RB,vars[v].TB,out,dst,rows,T,add);
   if(memcmp(dst,ref,4*n)){printf("MISMATCH %s rows=%d add=%d\n",vars[v].name,rows,add);return 1;}
  }
  printf("rows=%d T=%d %s exact=YES all variants\n",rows,T,add?"add(resid)":"copy");
  int reps=2000;double times[NV][15];
  for(int round=0;round<ROUNDS;round++)for(int k=0;k<NV;k++){
   int v=(k+round)%NV;
   memcpy(dst,base,4*n);
   double t0=now();
   for(int i=0;i<reps;i++)run_var(vars[v].var,vars[v].RB,vars[v].TB,out,dst,rows,T,add);
   times[v][round]=(now()-t0)/reps*1e6;
  }
  char lab[64];snprintf(lab,sizeof lab,"rows=%d %s",rows,add?"add":"copy");
  report(lab,times,ROUNDS);
  free(out);free(dst);free(ref);free(base);
 }
 // composite: per layer copy 2048,1024,1024,3072,3072 + add 1024 x2
 int crow[5]={2048,1024,1024,3072,3072};
 for(int rot=0;rot<2;rot++){
  int sets=rot?8:1;
  // per set: out_c sized 3072*T, dsts per call
  float**outs=malloc(8*sets),**dsts=malloc(8*sets*7);
  for(int st=0;st<sets;st++){
   outs[st]=malloc(4*3072*T);srand(100+st);
   for(int i=0;i<3072*T;i++)outs[st][i]=(rand()%2000-1000)*0.001f;
   for(int c=0;c<7;c++){int rows=c<5?crow[c]:1024;dsts[st*7+c]=malloc(4*rows*T);
    for(int i=0;i<rows*T;i++)dsts[st*7+c][i]=0.001f*(i%97);}
  }
  int reps=400;double times[NV][15];
  for(int round=0;round<ROUNDS;round++)for(int k=0;k<NV;k++){
   int v=(k+round)%NV;
   double t0=now();
   for(int i=0;i<reps;i++){
    int st=i%sets;
    for(int c=0;c<5;c++)run_var(vars[v].var,vars[v].RB,vars[v].TB,outs[st],dsts[st*7+c],crow[c],T,0);
    for(int c=5;c<7;c++)run_var(vars[v].var,vars[v].RB,vars[v].TB,outs[st],dsts[st*7+c],1024,T,1);
   }
   times[v][round]=(now()-t0)/reps*1e6;
  }
  report(rot?"composite_rot8":"composite_hot",times,ROUNDS);
  for(int st=0;st<sets;st++){free(outs[st]);for(int c=0;c<7;c++)free(dsts[st*7+c]);}
  free(outs);free(dsts);
 }
 return 0;
}
