// s423 micro proxy [VM t1]: scalar f32_to_f16 loop vs AVX2
// branchless emulation of kv16_store op sequence, N=57344
// (one decode token of K+V conversions). Paired interleaved.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint16_t scalar_one(float x){
  uint32_t bits; memcpy(&bits,&x,4);
  uint16_t sign=(bits>>16)&0x8000; int exp=(bits>>23)&0xff;
  uint32_t frac=bits&0x7fffff;
  if(exp==255) return sign|0x7c00|(frac?0x200:0);
  int e=exp-112;
  if(e>=31) return sign|0x7c00;
  if(e<=0){ if(e<-10) return sign;
    uint32_t m=frac|0x800000, sh=14-e, half=m>>sh;
    uint32_t rem=m&((1u<<sh)-1), hw=1u<<(sh-1);
    if(rem>hw||(rem==hw&&(half&1))) half++;
    return sign|(uint16_t)half; }
  uint32_t half=((uint32_t)e<<10)|(frac>>13), rem=frac&0x1fff;
  if(rem>0x1000||(rem==0x1000&&(half&1))) half++;
  return sign|(uint16_t)half;
}
static void scalar_all(const float*in,uint16_t*out,int n){
  for(int i=0;i<n;i++) out[i]=scalar_one(in[i]);
}
static void simd_all(const float*in,uint16_t*out,int n){
  const __m256i one=_mm256_set1_epi32(1), zero=_mm256_setzero_si256();
  for(int i=0;i<n;i+=8){
    __m256i bits=_mm256_loadu_si256((const __m256i*)(in+i));
    __m256i sign=_mm256_and_si256(_mm256_srli_epi32(bits,16),_mm256_set1_epi32(0x8000));
    __m256i exp=_mm256_and_si256(_mm256_srli_epi32(bits,23),_mm256_set1_epi32(0xff));
    __m256i frac=_mm256_and_si256(bits,_mm256_set1_epi32(0x7fffff));
    __m256i e=_mm256_sub_epi32(exp,_mm256_set1_epi32(112));
    __m256i e_c=_mm256_min_epi32(_mm256_max_epi32(e,zero),_mm256_set1_epi32(31));
    __m256i half_n=_mm256_or_si256(_mm256_slli_epi32(e_c,10),_mm256_srli_epi32(frac,13));
    __m256i rem_n=_mm256_and_si256(frac,_mm256_set1_epi32(0x1fff));
    __m256i inc_n=_mm256_add_epi32(
      _mm256_and_si256(_mm256_cmpgt_epi32(rem_n,_mm256_set1_epi32(0x1000)),one),
      _mm256_and_si256(_mm256_cmpeq_epi32(rem_n,_mm256_set1_epi32(0x1000)),
                       _mm256_and_si256(half_n,one)));
    __m256i shift=_mm256_min_epi32(_mm256_max_epi32(
      _mm256_sub_epi32(_mm256_set1_epi32(14),e),one),_mm256_set1_epi32(25));
    __m256i m=_mm256_or_si256(frac,_mm256_set1_epi32(0x800000));
    __m256i half_s=_mm256_srlv_epi32(m,shift);
    __m256i rem_s=_mm256_and_si256(m,_mm256_sub_epi32(_mm256_sllv_epi32(one,shift),one));
    __m256i hw=_mm256_sllv_epi32(one,_mm256_sub_epi32(shift,one));
    __m256i inc_s=_mm256_add_epi32(
      _mm256_and_si256(_mm256_cmpgt_epi32(rem_s,hw),one),
      _mm256_and_si256(_mm256_cmpeq_epi32(rem_s,hw),_mm256_and_si256(half_s,one)));
    __m256i mag=_mm256_blendv_epi8(
      _mm256_blendv_epi8(_mm256_add_epi32(half_s,inc_s),zero,
                         _mm256_cmpgt_epi32(_mm256_set1_epi32(-11),e)),
      _mm256_add_epi32(half_n,inc_n),_mm256_cmpgt_epi32(e,zero));
    mag=_mm256_blendv_epi8(mag,_mm256_set1_epi32(0x7c00),
                           _mm256_cmpgt_epi32(e,_mm256_set1_epi32(30)));
    __m256i payload=_mm256_and_si256(_mm256_cmpgt_epi32(frac,zero),
                                     _mm256_set1_epi32(0x200));
    mag=_mm256_blendv_epi8(mag,_mm256_or_si256(_mm256_set1_epi32(0x7c00),payload),
                           _mm256_cmpeq_epi32(exp,_mm256_set1_epi32(255)));
    __m256i r=_mm256_or_si256(sign,mag);
    __m128i lo=_mm256_castsi256_si128(r), hi=_mm256_extracti128_si256(r,1);
    _mm_storeu_si128((__m128i*)(out+i),_mm_packus_epi32(lo,hi));
  }
}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+t.tv_nsec*1e-9;}
int main(){
  int n=57344; float*in=malloc(n*4); uint16_t*a=malloc(n*2),*b=malloc(n*2);
  srand(423); for(int i=0;i<n;i++) in[i]=(rand()/(float)RAND_MAX-0.5f)*8.0f;
  scalar_all(in,a,n); simd_all(in,b,n);
  int bad=0; for(int i=0;i<n;i++) if(a[i]!=b[i]) bad++;
  printf("micro exact mismatches=%d/%d\n",bad,n);
  double ts[9],tv[9];
  for(int r=0;r<9;r++){
    // ABBA-ish: alternate order per round, 200 reps each
    double t0;
    if(r%2==0){ t0=now(); for(int k=0;k<200;k++) scalar_all(in,a,n); ts[r]=now()-t0;
                t0=now(); for(int k=0;k<200;k++) simd_all(in,b,n); tv[r]=now()-t0; }
    else      { t0=now(); for(int k=0;k<200;k++) simd_all(in,b,n); tv[r]=now()-t0;
                t0=now(); for(int k=0;k<200;k++) scalar_all(in,a,n); ts[r]=now()-t0; }
    printf("round %d scalar_ms/token=%.4f simd_ms/token=%.4f ratio=%.2f\n",
           r,ts[r]/200*1e3,tv[r]/200*1e3,ts[r]/tv[r]);
  }
  // medians
  for(int i=0;i<9;i++)for(int j=i+1;j<9;j++){
    if(ts[i]>ts[j]){double t=ts[i];ts[i]=ts[j];ts[j]=t;}
    if(tv[i]>tv[j]){double t=tv[i];tv[i]=tv[j];tv[j]=t;}}
  printf("median scalar_ms/token=%.4f simd_ms/token=%.4f ratio=%.2f saved_ms/token=%.4f\n",
         ts[4]/200*1e3,tv[4]/200*1e3,ts[4]/tv[4],(ts[4]-tv[4])/200*1e3);
  return bad!=0;
}
