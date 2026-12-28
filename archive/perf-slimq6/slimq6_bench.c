// s198 slim Q6 repack: C intrinsics paired bench [VM t1]
// Layouts per 256-elem block (16 subblocks x16, i8 scales[16], f32 d):
//  A r32i8-276 : u[256] u8 (c+32) + scales + d          = 276 B
//  B lohi-212  : lo4 packed[128] + hi2 packed[64] + meta = 212 B
//  C hybrid-244: u[128] (sub 0-7) + lo4[64]+hi2[32] (sub 8-15) + meta = 244 B
// Kernel: maddubs(u,q) pairs -> madd ones -> per-subblock T, -32*bsum corr.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define ROWS 24576
#define BLK 4
static uint64_t rngs=0x1234567ULL;
static uint32_t rnd(void){rngs^=rngs<<13;rngs^=rngs>>7;rngs^=rngs<<17;return (uint32_t)(rngs>>32);}
static int8_t qact[BLK*256]; static int bsum[BLK*16];
static uint8_t *dataA,*dataB,*dataC; static float outA[ROWS],outB[ROWS],outC[ROWS];
// oracle T per subblock from u
static void oracle(const uint8_t*u,int blk,int*T){
 for(int j=0;j<16;j++){long s=0;for(int k=0;k<16;k++)s+=(int)u[j*16+k]*qact[blk*256+j*16+k];T[j]=(int)s-32*bsum[blk*16+j];}}
// maddubs 32 u x 32 q -> T for 2 subblocks
static inline void madd32(__m256i u,__m256i q,int blk,int j,int*T){
 __m256i p=_mm256_maddubs_epi16(u,q);            // 16 i16 pair sums
 __m256i s=_mm256_madd_epi16(p,_mm256_set1_epi16(1)); // 8 i32 groups of 4
 int32_t v[8]; _mm256_storeu_si256((__m256i*)v,s);
 T[j]=v[0]+v[1]+v[2]+v[3]-32*bsum[blk*16+j];
 T[j+1]=v[4]+v[5]+v[6]+v[7]-32*bsum[blk*16+j+1];}
static inline __m256i loadq(int blk,int off){return _mm256_loadu_si256((const __m256i*)(qact+blk*256+off));}
static float epi(const int*T,const int8_t*sc,float d){double a=0;for(int j=0;j<16;j++)a+=(double)sc[j]*T[j];return (float)(a*d);}
// unpack 64 lo4 (32 packed bytes: byte k = lo[k]|lo[k+32]<<4) -> 2 u8 vecs
static inline void unpack_lo(const uint8_t*p,__m256i*lo0,__m256i*lo1){
 __m256i x=_mm256_loadu_si256((const __m256i*)p);
 *lo0=_mm256_and_si256(x,_mm256_set1_epi8(0x0F));
 *lo1=_mm256_and_si256(_mm256_srli_epi16(x,4),_mm256_set1_epi8(0x0F));}
// unpack 64 hi2 (16 bytes, 4 per byte) -> 2 u8 vecs (vals 0..3), via 128-bit expand
static inline __m256i pack4(__m256i a,__m256i b,__m256i c,__m256i d){
 // a,b,c,d: 8 epi32 vals each -> u8 vec [a(8) b(8) c(8) d(8)]
 __m256i ab=_mm256_packus_epi32(a,b), cd=_mm256_packus_epi32(c,d); // epi16
 __m256i p=_mm256_packus_epi16(ab,cd);
 return _mm256_permutexvar_epi8(_mm256_setr_epi8(0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23,8,9,10,11,24,25,26,27,12,13,14,15,28,29,30,31),p);}
static inline void unpack_hi(const uint8_t*p,__m256i*h0,__m256i*h1){
 __m128i x=_mm_loadu_si128((const __m128i*)p);
 __m256i x32=_mm256_cvtepu8_epi32(x);
 __m256i y32=_mm256_cvtepu8_epi32(_mm_srli_si128(x,8));
 __m256i m=_mm256_set1_epi32(3);
 __m256i f0=_mm256_and_si256(x32,m), f1=_mm256_and_si256(_mm256_srli_epi32(x32,2),m);
 __m256i f2=_mm256_and_si256(_mm256_srli_epi32(x32,4),m), f3=_mm256_and_si256(_mm256_srli_epi32(x32,6),m);
 __m256i g0=_mm256_and_si256(y32,m), g1=_mm256_and_si256(_mm256_srli_epi32(y32,2),m);
 __m256i g2=_mm256_and_si256(_mm256_srli_epi32(y32,4),m), g3=_mm256_and_si256(_mm256_srli_epi32(y32,6),m);
 *h0=pack4(f0,g0,f1,g1); *h1=pack4(f2,g2,f3,g3);}
// NOTE hi field-major packing: hi byte b (b<16) fields = elems [b, b+16, b+32, b+48] of the 64-group.
// lo packing: byte k = lo[k] | lo[k+32]<<4 within 64-group. q must be permuted to match:
// we instead permute q at bench setup per layout? Simpler: convert stores lo/hi such that
// unpacked vec order = natural elem order. unpack_lo gives [0..31],[32..63] natural. 
// unpack_hi field-major gives [0..15,16..31,32..47,48..63] natural. Good.
static void runA(void){for(int r=0;r<ROWS;r++){double acc=0;
 for(int b=0;b<BLK;b++){const uint8_t*p=dataA+((size_t)r*BLK+b)*276;int T[16];
  for(int j=0;j<16;j+=2)madd32(_mm256_loadu_si256((const __m256i*)(p+j*16)),loadq(b,j*16),b,j,T);
  acc+=epi(T,(const int8_t*)(p+256),*(const float*)(p+272));}
 outA[r]=(float)acc;}}
static void slim64(const uint8_t*lo,const uint8_t*hi,int blk,int j0,int*T){
 // 64 elems = 4 subblocks starting j0; u = lo + 16*hi
 __m256i lo0,lo1,h0,h1; unpack_lo(lo,&lo0,&lo1); unpack_hi(hi,&h0,&h1);
 __m256i u0=_mm256_add_epi8(lo0,_mm256_slli_epi16(h0,4));
 __m256i u1=_mm256_add_epi8(lo1,_mm256_slli_epi16(h1,4));
 // slli_epi16 shifts within 16-bit lanes: hi byte in low/high of lane; hi<4 so <<4 stays in byte? 
 // byte at odd position: value<<4 crosses into next byte bits but masked? hi<=3, <<4 <=48 fits byte,
 // but lane shift moves odd byte's bits into next byte. Fix: and with 0x30 after shift? odd byte becomes
 // (hi<<4) in bits 12-15 of lane = high nibble of odd byte: correct position! even byte bits 4-7 correct.
 madd32(u0,loadq(blk,j0*16),blk,j0,T); madd32(u1,loadq(blk,j0*16+32),blk,j0+2,T);}
static void runB(void){for(int r=0;r<ROWS;r++){double acc=0;
 for(int b=0;b<BLK;b++){const uint8_t*p=dataB+((size_t)r*BLK+b)*212;int T[16];
  for(int g=0;g<4;g++)slim64(p+g*32,p+128+g*16,b,g*4,T);
  acc+=epi(T,(const int8_t*)(p+192),*(const float*)(p+208));}
 outB[r]=(float)acc;}}
static void runC(void){for(int r=0;r<ROWS;r++){double acc=0;
 for(int b=0;b<BLK;b++){const uint8_t*p=dataC+((size_t)r*BLK+b)*244;int T[16];
  for(int j=0;j<8;j+=2)madd32(_mm256_loadu_si256((const __m256i*)(p+j*16)),loadq(b,j*16),b,j,T);
  slim64(p+128,p+192,b,8,T); slim64(p+160,p+208,b,12,T);
  acc+=epi(T,(const int8_t*)(p+224),*(const float*)(p+240));}
 outC[r]=(float)acc;}}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){
 for(int i=0;i<BLK*256;i++)qact[i]=(int8_t)((int)(rnd()%255)-127);
 for(int b=0;b<BLK;b++)for(int j=0;j<16;j++){int s=0;for(int k=0;k<16;k++)s+=qact[b*256+j*16+k];bsum[b*16+j]=s;}
 size_t n=(size_t)ROWS*BLK;
 dataA=malloc(n*276);dataB=malloc(n*212);dataC=malloc(n*244);
 for(size_t i=0;i<n;i++){uint8_t u[256];for(int k=0;k<256;k++)u[k]=rnd()%64;
  int8_t sc[16];for(int j=0;j<16;j++)sc[j]=(int8_t)((int)(rnd()%255)-127);
  float d=0.001f*(1+rnd()%100);
  uint8_t*a=dataA+i*276;memcpy(a,u,256);memcpy(a+256,sc,16);memcpy(a+272,&d,4);
  uint8_t*bb=dataB+i*212;
  for(int g=0;g<4;g++){for(int k=0;k<32;k++)bb[g*32+k]=(u[g*64+k]&15)|((u[g*64+k+32]&15)<<4);
   for(int by=0;by<16;by++){int v=0;for(int f=0;f<4;f++)v|=((u[g*64+by+f*16]>>4)&3)<<(2*f);bb[128+g*16+by]=v;}}
  memcpy(bb+192,sc,16);memcpy(bb+208,&d,4);
  uint8_t*c=dataC+i*244;memcpy(c,u,128);
  for(int g=0;g<2;g++){int base=128+g*64;
   for(int k=0;k<32;k++)c[128+g*32+k]=(u[base+k]&15)|((u[base+k+32]&15)<<4);
   for(int by=0;by<16;by++){int v=0;for(int f=0;f<4;f++)v|=((u[base+by+f*16]>>4)&3)<<(2*f);c[192+g*16+by]=v;}}
  memcpy(c+224,sc,16);memcpy(c+240,&d,4);
  if(i==0){int T[16];oracle(u,0,T);printf("oracle T0=%d T15=%d\n",T[0],T[15]);}}
 runA();runB();runC();
 int bad=0;for(int r=0;r<ROWS;r++){if(outA[r]!=outB[r]||outA[r]!=outC[r])bad++;}
 printf("exact rows bad=%d/%d out0=%f\n",bad,ROWS,outA[0]);
 if(bad)return 1;
 const char*names[3]={"A276","B212","C244"};void(*fns[3])(void)={runA,runB,runC};
 double best[3]={1e9,1e9,1e9};double ratios[3][15];
 for(int round=0;round<15;round++){double t[3];
  for(int o=0;o<3;o++){int v=(o+round)%3;double s=now();fns[v]();t[v]=now()-s;if(t[v]<best[v])best[v]=t[v];}
  for(int v=0;v<3;v++)ratios[v][round]=t[0]/t[v];
  printf("round %d ms A=%.2f B=%.2f C=%.2f\n",round,t[0]*1e3,t[1]*1e3,t[2]*1e3);}
 for(int v=0;v<3;v++){ // median ratio
  double s[15];memcpy(s,ratios[v],sizeof s);
  for(int i=0;i<15;i++)for(int j=i+1;j<15;j++)if(s[j]<s[i]){double x=s[i];s[i]=s[j];s[j]=x;}
  double gelem=(double)ROWS*BLK*256/best[v]/1e9;
  printf("%s best %.2f ms %.2f Gelem/s paired-median vs A %.3f\n",names[v],best[v]*1e3,gelem,s[7]);}
 return 0;}
