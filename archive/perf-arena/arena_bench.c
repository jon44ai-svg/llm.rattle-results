// s201 bump-arena prototype: fragmented RepStore replica (malloc +
// advise-large, s156 step 1) vs one 2MiB-aligned bump arena advised
// once (step 2) vs same arena MADV_NOHUGEPAGE control. Sub-alloc sizes
// are the real RepStore sizes (gen_sizes.py), capped subset for RAM.
// Paired same-round stream ratios [VM t1]; checksums must match.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sys/mman.h>
#include "sizes.h"
#define HP (2u<<20)
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t stream(const uint8_t*p,size_t n){
  uint64_t s=0; const uint64_t*q=(const uint64_t*)p;
  for(size_t i=0;i<n/8;i++) s+=q[i]+(s<<1);
  return s;}
static long smaps_huge_kb(const void*base,size_t len){
  FILE*f=fopen("/proc/self/smaps","r"); char line[512]; long tot=0;
  uintptr_t lo=(uintptr_t)base, hi=lo+len; int in=0;
  while(fgets(line,sizeof line,f)){
    unsigned long a,b; char perms[8];
    if(sscanf(line,"%lx-%lx %7s",&a,&b,perms)==3)
      in = (a<hi && b>lo);
    else if(in && !strncmp(line,"AnonHugePages:",14))
      tot+=atol(line+14);
  }
  fclose(f); return tot;}
typedef struct{uint8_t**ptr;size_t n,bytes;} Frag;
static Frag make_frag(void){
  Frag fr={malloc(SUB_N*sizeof(void*)),SUB_N,SUB_BYTES};
  for(unsigned i=0;i<SUB_N;i++){
    fr.ptr[i]=malloc(SUB_SIZES[i]);
    if(!fr.ptr[i]){perror("malloc");exit(1);}
    // advise whole-2MiB aligned span inside the alloc (s156 step 1)
    uintptr_t a=((uintptr_t)fr.ptr[i]+HP-1)&~(uintptr_t)(HP-1);
    uintptr_t e=((uintptr_t)fr.ptr[i]+SUB_SIZES[i])&~(uintptr_t)(HP-1);
    if(e>a) madvise((void*)a,e-a,MADV_HUGEPAGE);
    memset(fr.ptr[i],(int)(i&0xff),SUB_SIZES[i]);
  } return fr;}
static uint64_t stream_frag(const Frag*fr){
  uint64_t s=0;
  for(unsigned i=0;i<fr->n;i++) s+=stream(fr->ptr[i],SUB_SIZES[i]);
  return s;}
static uint8_t*raw_of[4]; static int nraw;
static uint8_t*make_arena(int huge,size_t*out_len){
  size_t need=0;
  for(unsigned i=0;i<SUB_N;i++){need=(need+63)&~(size_t)63;need+=SUB_SIZES[i];}
  size_t len=(need+HP-1)&~(size_t)(HP-1);
  uint8_t*raw=mmap(NULL,len+HP,PROT_READ|PROT_WRITE,
                   MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(raw==MAP_FAILED){perror("mmap");exit(1);}
  uint8_t*base=(uint8_t*)(((uintptr_t)raw+HP-1)&~(uintptr_t)(HP-1));
  madvise(base,len,huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
  size_t o=0;
  for(unsigned i=0;i<SUB_N;i++){o=(o+63)&~(size_t)63;
    memset(base+o,(int)(i&0xff),SUB_SIZES[i]); o+=SUB_SIZES[i];}
  if(huge){int rc=madvise(base,len,25 /*MADV_COLLAPSE*/);
    printf("MADV_COLLAPSE rc=%d\n",rc);}
  raw_of[nraw++]=raw; *out_len=len; return base;}
static int cmp(const void*a,const void*b){
  double x=*(const double*)a,y=*(const double*)b;
  return x<y?-1:x>y;}
static double med(double*v,int n){qsort(v,n,8,cmp);return v[n/2];}
int main(int argc,char**argv){
  int rounds=argc>1?atoi(argv[1]):9;
  size_t alen; uint8_t*arena=make_arena(1,&alen);
  printf("subset allocs=%u bytes=%u arena_len=%zu\n",SUB_N,SUB_BYTES,alen);
  printf("arena-huge AnonHugePages=%ld kB (%.1f%% of subset)\n",
         smaps_huge_kb(arena,alen),
         100.0*smaps_huge_kb(arena,alen)*1024/SUB_BYTES);
  uint64_t ca=stream(arena,alen);
  // Phase 1: arena-huge vs arena-nohuge (same layout, advice only)
  size_t blen; uint8_t*base=make_arena(0,&blen);
  printf("arena-nohuge AnonHugePages=%ld kB\n",smaps_huge_kb(base,blen));
  if(stream(base,blen)!=ca){puts("CHECKSUM MISMATCH phase1");return 1;}
  double *r1=malloc(rounds*8);
  for(int r=0;r<rounds;r++){
    double ta,tb;
    if(r%2==0){double t=now();if(stream(arena,alen)!=ca)return 1;ta=now()-t;
                t=now();if(stream(base,blen)!=ca)return 1;tb=now()-t;}
    else{double t=now();if(stream(base,blen)!=ca)return 1;tb=now()-t;
         t=now();if(stream(arena,alen)!=ca)return 1;ta=now()-t;}
    r1[r]=ta/tb; printf("p1 round %d huge/nohuge=%.3f\n",r,r1[r]);}
  printf("arena huge/nohuge paired median=%.3f [VM t1]\n",med(r1,rounds));
  printf("arena-huge AnonHugePages after p1=%ld kB\n",smaps_huge_kb(arena,alen));
  munmap(raw_of[1],blen+HP);
  // Phase 2: arena-huge vs fragmented advised (step2 vs step1)
  Frag fr=make_frag();
  long fh=0; for(unsigned i=0;i<SUB_N;i++)
    fh+=smaps_huge_kb(fr.ptr[i],SUB_SIZES[i]);
  printf("frag AnonHugePages~%ld kB (%.1f%% of subset; per-VMA sum "
         "may double-count shared VMAs)\n",fh,100.0*fh*1024/SUB_BYTES);
  uint64_t cf=stream_frag(&fr);
  // checksums differ by construction (arena pad bytes); compare frag
  // against itself across rounds, arena against ca.
  double *r2=malloc(rounds*8);
  for(int r=0;r<rounds;r++){
    double ta,tf;
    if(r%2==0){double t=now();if(stream(arena,alen)!=ca)return 1;ta=now()-t;
                t=now();if(stream_frag(&fr)!=cf)return 1;tf=now()-t;}
    else{double t=now();if(stream_frag(&fr)!=cf)return 1;tf=now()-t;
         t=now();if(stream(arena,alen)!=ca)return 1;ta=now()-t;}
    r2[r]=ta/tf; printf("p2 round %d arena/frag=%.3f\n",r,r2[r]);}
  printf("arena/frag paired median=%.3f [VM t1]\n",med(r2,rounds));
  printf("checksums ok arena=%llx frag=%llx\n",
         (unsigned long long)ca,(unsigned long long)cf);
  return 0;}
