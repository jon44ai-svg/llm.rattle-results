// s408 Q6 unpack-once pair + s409 quant_repack fusion micro [VM t1]
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t rng=88172645463325252ULL;
static uint8_t rnd(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng>>56;}
// ---- s408: packed 6-bit weights 1024x3072, acts i8 T=128 ----
// packed: 4 values / 3 bytes. unpack row -> i8 scratch (val-32)
#define R 1024
#define C 3072
#define T 128
static uint8_t *wp; static int8_t *acts,*scratch; static int32_t *outA,*outB;
static void unpack_row(int r,int8_t*dst){
  const uint8_t*p=wp+(size_t)r*(C/4*3);
  for(int i=0;i<C/4;i++){uint32_t v=p[3*i]|(p[3*i+1]<<8)|(p[3*i+2]<<16);
    dst[4*i]=(v&63)-32;dst[4*i+1]=((v>>6)&63)-32;
    dst[4*i+2]=((v>>12)&63)-32;dst[4*i+3]=((v>>18)&63)-32;}
}
static void dot_half(int r,int t0,int32_t*out){
  for(int t=t0;t<t0+64;t++){int32_t s=0;const int8_t*a=acts+(size_t)t*C;
    for(int c=0;c<C;c++)s+=scratch[c]*a[c];out[(size_t)r*T+t]=s;}
}
static void kernel_pair(int once,int32_t*out){ // pair of 64-token blocks
  for(int r=0;r<R;r++){
    if(once){unpack_row(r,scratch);dot_half(r,0,out);dot_half(r,64,out);}
    else{unpack_row(r,scratch);dot_half(r,0,out);
         unpack_row(r,scratch);dot_half(r,64,out);}
  }
}
// ---- s409: quantize_repack T=128 cols=1024, ActsT layout ----
#define QC 1024
static float *x,*dA,*dB; static int8_t *qsA,*qsB; static int16_t *bsA,*bsB;
static void quant_block(const float*src,int8_t*q,float*d,int16_t*bs){
  float amax=0;for(int i=0;i<256;i++){float a=fabsf(src[i]);if(a>amax)amax=a;}
  float scale=amax/127.0f;*d=scale;float inv=scale?1.0f/scale:0;
  for(int j=0;j<16;j++){int s=0;
    for(int i=0;i<16;i++){int v=lrintf(src[j*16+i]*inv);
      if(v>127)v=127;if(v<-127)v=-127;q[j*16+i]=v;s+=v;}
    bs[j]=s;}
}
static void quant_engine(){ // tmp then scatter (engine form)
  int8_t tmp[256];float d;int16_t bs[16];
  for(int t=0;t<T;t++)for(int b=0;b<QC/256;b++){
    quant_block(x+(size_t)t*QC+b*256,tmp,&d,bs);
    dA[b*T+t]=d;
    for(int j=0;j<16;j++)bsA[(b*16+j)*T+t]=bs[j];
    for(int i=0;i<256;i++)qsA[(size_t)(b*256+i)*T+t]=tmp[i];
  }
}
static void quant_fused(){ // single pass, direct ActsT writes, bsums inline
  for(int t=0;t<T;t++)for(int b=0;b<QC/256;b++){
    const float*src=x+(size_t)t*QC+b*256;
    float amax=0;for(int i=0;i<256;i++){float a=fabsf(src[i]);if(a>amax)amax=a;}
    float scale=amax/127.0f;dB[b*T+t]=scale;float inv=scale?1.0f/scale:0;
    for(int j=0;j<16;j++){int s=0;
      for(int i=0;i<16;i++){int v=lrintf(src[j*16+i]*inv);
        if(v>127)v=127;if(v<-127)v=-127;
        qsB[(size_t)(b*256+j*16+i)*T+t]=v;s+=v;}
      bsB[(b*16+j)*T+t]=s;}
  }
}
static int cmpd(const void*a,const void*b){double d=*(double*)a-*(double*)b;return d<0?-1:d>0;}
int main(){
  wp=malloc((size_t)R*C/4*3);acts=malloc((size_t)T*C);scratch=malloc(C);
  outA=malloc((size_t)R*T*4);outB=malloc((size_t)R*T*4);
  for(size_t i=0;i<(size_t)R*C/4*3;i++)wp[i]=rnd();
  for(size_t i=0;i<(size_t)T*C;i++)acts[i]=(int8_t)rnd();
  x=malloc((size_t)T*QC*4);qsA=malloc((size_t)QC*T);qsB=malloc((size_t)QC*T);
  dA=malloc(4*T*4);dB=malloc(4*T*4);bsA=malloc(64*T*2);bsB=malloc(64*T*2);
  for(size_t i=0;i<(size_t)T*QC;i++)x[i]=((int)rnd()-128)/16.0f;
  kernel_pair(0,outA);kernel_pair(1,outB);
  printf("s408 exact=%d\n",!memcmp(outA,outB,(size_t)R*T*4));
  quant_engine();quant_fused();
  printf("s409 exact=%d\n",!memcmp(qsA,qsB,(size_t)QC*T)&&!memcmp(dA,dB,4*T*4)&&!memcmp(bsA,bsB,64*T*2));
  double r408[7],r409[7];
  for(int round=0;round<7;round++){
    double t0,t1,t2;
    if(round%2){t0=now();kernel_pair(1,outB);kernel_pair(1,outB);kernel_pair(1,outB);t1=now();kernel_pair(0,outA);kernel_pair(0,outA);kernel_pair(0,outA);t2=now();
      r408[round]=(t2-t1)/(t1-t0);}
    else{t0=now();kernel_pair(0,outA);kernel_pair(0,outA);kernel_pair(0,outA);t1=now();kernel_pair(1,outB);kernel_pair(1,outB);kernel_pair(1,outB);t2=now();
      r408[round]=(t1-t0)/(t2-t1);}
    // quant: 20 reps each for timer resolution
    if(round%2){t0=now();for(int k=0;k<50;k++)quant_fused();t1=now();
      for(int k=0;k<50;k++)quant_engine();t2=now();r409[round]=(t2-t1)/(t1-t0);}
    else{t0=now();for(int k=0;k<50;k++)quant_engine();t1=now();
      for(int k=0;k<50;k++)quant_fused();t2=now();r409[round]=(t1-t0)/(t2-t1);}
    printf("round %d s408=%.3f s409=%.3f\n",round,r408[round],r409[round]);
  }
  qsort(r408,7,8,cmpd);qsort(r409,7,8,cmpd);
  printf("MEDIAN s408=%.3f [%.3f..%.3f] s409=%.3f [%.3f..%.3f]\n",
    r408[3],r408[0],r408[6],r409[3],r409[0],r409[6]);
  return 0;
}
