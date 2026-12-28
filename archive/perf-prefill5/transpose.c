// s405/s406: transpose-add/copy loop-order variants around an
// AVX2 8x8 tile (mirrors engine transpose8_tile). Exact vs scalar.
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
// variant 0: current engine order t-outer, r inner
// variant 1: row-block RB outer, t inner, r inner
// variant 2: r-outer (RB=rows), t inner
static void run_var(int var,int RB,const float*out,float*dst,int rows,int T,int add){
 if(var==0){for(int t0=0;t0<T;t0+=8)for(int r0=0;r0<rows;r0+=8)tile8(out,dst,rows,T,r0,t0,add);}
 else if(var==1){for(int rb=0;rb<rows;rb+=RB)for(int t0=0;t0<T;t0+=8)for(int r0=rb;r0<rb+RB&&r0<rows;r0+=8)tile8(out,dst,rows,T,r0,t0,add);}
 else {for(int r0=0;r0<rows;r0+=8)for(int t0=0;t0<T;t0+=8)tile8(out,dst,rows,T,r0,t0,add);}
}
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(){
 int shapes[][2]={{1024,128},{3072,128},{2048,128}};
 for(int s=0;s<3;s++)for(int add=0;add<2;add++){
  int rows=shapes[s][0],T=shapes[s][1];
  float*out=malloc(4*rows*T),*dst=malloc(4*rows*T),*ref=malloc(4*rows*T),*base=malloc(4*rows*T);
  srand(42+s);
  for(int i=0;i<rows*T;i++){out[i]=(rand()%2000-1000)*0.001f;base[i]=(rand()%2000-1000)*0.001f;}
  memcpy(ref,base,4*rows*T);
  for(int t=0;t<T;t++)for(int r=0;r<rows;r++){if(add)ref[t*rows+r]+=out[r*T+t];else ref[t*rows+r]=out[r*T+t];}
  struct{int var,RB;const char*name;} vars[]={{0,0,"cur_t_outer"},{1,32,"rb32"},{1,64,"rb64"},{1,128,"rb128"},{1,256,"rb256"},{2,0,"r_outer"}};
  int reps=2000;
  double times[6][9];
  for(int v=0;v<6;v++){
   memcpy(dst,base,4*rows*T);run_var(vars[v].var,vars[v].RB,out,dst,rows,T,add);
   if(memcmp(dst,ref,4*rows*T)){printf("MISMATCH %s rows=%d add=%d\n",vars[v].name,rows,add);return 1;}
  }
  for(int round=0;round<9;round++)for(int v=0;v<6;v++){
   int vv=(v+round)%6; // rotate order
   memcpy(dst,base,4*rows*T);
   double t0=now();
   for(int i=0;i<reps;i++)run_var(vars[vv].var,vars[vv].RB,out,dst,rows,T,add);
   times[vv][round]=(now()-t0)/reps*1e6;
   if(add&&memcmp(dst,ref,4*rows*T)&&reps%2==0){/*add accumulates; skip*/}
  }
  printf("rows=%d T=%d %s exact=YES [VM t1] us/call median:",rows,T,add?"add(resid)":"copy(transpose)");
  double med[6];
  for(int v=0;v<6;v++){qsort(times[v],9,8,cmpd);med[v]=times[v][4];printf(" %s=%.2f",vars[v].name,med[v]);}
  printf(" | ratio vs cur:");
  for(int v=1;v<6;v++)printf(" %s=%.3f",vars[v].name,med[0]/med[v]);
  printf("\n");fflush(stdout);
  free(out);free(dst);free(ref);free(base);
 }
 return 0;
}
