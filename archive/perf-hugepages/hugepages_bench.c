// s156: paired MADV_HUGEPAGE A/B on a 457,668,608 B weight-store-sized
// arena (engine-v17 repacked_bytes) + fragmented RepStore replica.
// Base = MADV_NOHUGEPAGE (4K), huge = MADV_HUGEPAGE (2M THP, mode=madvise).
// Patterns: sequential stream (decode-like), 64KiB chunks shuffled,
// one 64B line per 4KiB page shuffled (TLB stress). Paired same-round
// ratios, order alternates AB/BA. AnonHugePages verified via smaps.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>

static const size_t ARENA = 457668608ULL;
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec + t.tv_nsec*1e-9; }
static int cmp_d(const void*a,const void*b){ double x=*(double*)a,y=*(double*)b;
  return x<y?-1:x>y?1:0; }
static double median(double*v,int n){ qsort(v,n,sizeof(double),cmp_d);
  return n%2?v[n/2]:(v[n/2-1]+v[n/2])/2; }

// AnonHugePages kB summed over VMAs overlapping [lo,hi) ranges list.
typedef struct { uintptr_t lo,hi; } Range;
static long anon_huge_kb(Range*r,int nr){
  FILE*f=fopen("/proc/self/smaps","r"); if(!f) return -1;
  char line[512]; uintptr_t vlo=0,vhi=0; long total=0;
  while(fgets(line,sizeof line,f)){
    unsigned long a,b; char perms[8];
    if(sscanf(line,"%lx-%lx %7s",&a,&b,perms)==3){ vlo=a; vhi=b; continue; }
    long kb; if(sscanf(line,"AnonHugePages: %ld kB",&kb)==1 && kb>0){
      for(int i=0;i<nr;i++) if(vlo<r[i].hi && r[i].lo<vhi){ total+=kb; break; }
    }
  }
  fclose(f); return total;
}
static void fill_pattern(uint8_t*p,size_t n,size_t base_off){
  for(size_t off=0;off<n;off+=4096){
    size_t chunk=n-off<4096?n-off:4096;
    memset(p+off,(int)(((base_off+off)>>12)&0xff),chunk);
  }
}
static uint64_t stream_sum(const uint8_t*p,size_t n){
  const uint64_t*q=(const uint64_t*)p; size_t m=n/8;
  uint64_t a=0,b=0,c=0,d=0;
  for(size_t i=0;i+4<=m;i+=4){ a+=q[i]; b+=q[i+1]; c+=q[i+2]; d+=q[i+3]; }
  return a+b+c+d;
}
static uint32_t *perm(size_t n,uint64_t seed){
  uint32_t*v=malloc(n*4); for(size_t i=0;i<n;i++) v[i]=(uint32_t)i;
  uint64_t s=seed;
  for(size_t i=n-1;i>0;i--){ s=s*6364136223846793005ULL+1442695040888963407ULL;
    size_t j=(s>>33)%(i+1); uint32_t t=v[i]; v[i]=v[j]; v[j]=t; }
  return v;
}
// pattern: 0 stream, 1 64KiB chunks shuffled, 2 64B/page shuffled x16
static uint64_t run_pattern(const uint8_t*p,int pat,uint32_t*pc,uint32_t*pp){
  if(pat==0) return stream_sum(p,ARENA);
  if(pat==1){ uint64_t s=0; size_t nc=ARENA/65536;
    for(size_t i=0;i<nc;i++) s+=stream_sum(p+(size_t)pc[i]*65536,65536);
    return s; }
  uint64_t s=0; size_t np=ARENA/4096;
  for(int pass=0;pass<16;pass++)
    for(size_t i=0;i<np;i++){ const uint64_t*q=(const uint64_t*)(p+(size_t)pp[i]*4096);
      s+=q[0]+q[1]+q[2]+q[3]+q[4]+q[5]+q[6]+q[7]; }
  return s;
}
static void paired(const char*name,const uint8_t*base,const uint8_t*huge,
                   int pat,uint32_t*pc,uint32_t*pp,int rounds){
  double tb[32],th[32],ratio[32]; uint64_t sb=0,sh=0;
  for(int r=0;r<rounds;r++){
    double t0;
    if(r%2==0){ t0=now_s(); sb=run_pattern(base,pat,pc,pp); tb[r]=now_s()-t0;
                t0=now_s(); sh=run_pattern(huge,pat,pc,pp); th[r]=now_s()-t0; }
    else      { t0=now_s(); sh=run_pattern(huge,pat,pc,pp); th[r]=now_s()-t0;
                t0=now_s(); sb=run_pattern(base,pat,pc,pp); tb[r]=now_s()-t0; }
    ratio[r]=th[r]/tb[r];
  }
  double mb=median(tb,rounds),mh=median(th,rounds),mr=median(ratio,rounds);
  printf("%-28s base_med=%.4fs huge_med=%.4fs paired_huge/base_med=%.3f "
         "min=%.3f max=%.3f sum_match=%s\n",name,mb,mh,mr,
         ratio[0],ratio[rounds-1],sb==sh?"YES":"NO!!!");
  if(sb!=sh){ printf("CHECKSUM MISMATCH %s\n",name); exit(1); }
}

// ---- fragmented RepStore replica ----
// Sub-alloc sizes from engine-v17 convert_q4_nib64 / convert_q6 and the
// Qwen3-0.6B Q4_K_M tensor table (see audit.py): Q4 rows x cols shapes
// (1024x1024)x42 (2048x1024)x28 (1024x2048)x28 (3072x1024)x56
// (1024x3072)x14 =168; Q6 (1024x1024)x14 (1024x3072)x14 (151936x1024)x1 =29.
// dims here are (rows,cols) as engine sees them.
typedef struct { uint8_t**ptr; size_t*len; int n; size_t total; } Frag;
static void frag_build(Frag*fr,int huge){
  static const struct{int rows,cols,count,q6;} shapes[]={
    {1024,1024,42,0},{2048,1024,28,0},{1024,2048,28,0},{3072,1024,56,0},
    {1024,3072,14,0},{1024,1024,14,1},{1024,3072,14,1},{151936,1024,1,1}};
  int cap=1024; fr->ptr=malloc(cap*sizeof(void*)); fr->len=malloc(cap*8);
  fr->n=0; fr->total=0;
  for(unsigned si=0;si<sizeof(shapes)/sizeof(shapes[0]);si++)
   for(int t=0;t<shapes[si].count;t++){
    int rows=shapes[si].rows, cols=shapes[si].cols, blocks=cols/256;
    size_t subs[5]; int nsub;
    if(!shapes[si].q6){ int g=rows/64;
      subs[0]=(size_t)g*blocks*256*32; subs[1]=(size_t)g*blocks*8*64;
      subs[2]=subs[1]; subs[3]=(size_t)g*blocks*64*4; subs[4]=subs[3]; nsub=5;
    } else { int g=rows/32;
      subs[0]=(size_t)g*blocks*256*32; subs[1]=(size_t)g*blocks*16*32;
      subs[2]=(size_t)g*blocks*32*4; nsub=3; }
    for(int k=0;k<nsub;k++){
      uint8_t*p=malloc(subs[k]); if(!p){perror("malloc");exit(1);}
      uintptr_t a=((uintptr_t)p+4095)&~4095ULL;
      if(a+ (2ULL<<20) <= (uintptr_t)p+subs[k])
        madvise((void*)a,subs[k]-(a-(uintptr_t)p),
                huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
      fill_pattern(p,subs[k],fr->total);
      fr->ptr[fr->n]=p; fr->len[fr->n]=subs[k]; fr->n++; fr->total+=subs[k];
    }
   }
}
static uint64_t frag_stream(Frag*fr,int reverse){
  uint64_t s=0;
  for(int i=0;i<fr->n;i++){ int j=reverse?fr->n-1-i:i;
    s+=stream_sum(fr->ptr[j],fr->len[j]); }
  return s;
}
static void frag_paired(const char*name,Frag*base,Frag*huge,int reverse,int rounds){
  double tb[32],th[32],ratio[32]; uint64_t sb=0,sh=0;
  for(int r=0;r<rounds;r++){ double t0;
    if(r%2==0){ t0=now_s(); sb=frag_stream(base,reverse); tb[r]=now_s()-t0;
                t0=now_s(); sh=frag_stream(huge,reverse); th[r]=now_s()-t0; }
    else      { t0=now_s(); sh=frag_stream(huge,reverse); th[r]=now_s()-t0;
                t0=now_s(); sb=frag_stream(base,reverse); tb[r]=now_s()-t0; }
    ratio[r]=th[r]/tb[r]; }
  double mb=median(tb,rounds),mh=median(th,rounds),mr=median(ratio,rounds);
  printf("%-28s base_med=%.4fs huge_med=%.4fs paired_huge/base_med=%.3f "
         "min=%.3f max=%.3f sum_match=%s\n",name,mb,mh,mr,
         ratio[0],ratio[rounds-1],sb==sh?"YES":"NO!!!");
  if(sb!=sh){ printf("CHECKSUM MISMATCH %s\n",name); exit(1); }
}
static long frag_huge_kb(Frag*fr){
  Range*r=malloc(fr->n*sizeof(Range));
  for(int i=0;i<fr->n;i++){ r[i].lo=(uintptr_t)fr->ptr[i];
    r[i].hi=r[i].lo+fr->len[i]; }
  long kb=anon_huge_kb(r,fr->n); free(r); return kb;
}

int main(int argc,char**argv){
  int rounds=argc>1?atoi(argv[1]):11;
  char load[128]={0}; FILE*f=fopen("/proc/loadavg","r");
  if(f){ if(!fgets(load,sizeof load,f)){} fclose(f); }
  printf("arena=%zu rounds=%d loadavg=%s",ARENA,rounds,load);
  uint8_t*base=mmap(NULL,ARENA,PROT_READ|PROT_WRITE,
                    MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  uint8_t*huge=mmap(NULL,ARENA,PROT_READ|PROT_WRITE,
                    MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(base==MAP_FAILED||huge==MAP_FAILED){ perror("mmap"); return 1; }
  madvise(base,ARENA,MADV_NOHUGEPAGE);
  madvise(huge,ARENA,MADV_HUGEPAGE);
  fill_pattern(base,ARENA,0); fill_pattern(huge,ARENA,0);
  Range rb={(uintptr_t)base,(uintptr_t)base+ARENA};
  Range rh={(uintptr_t)huge,(uintptr_t)huge+ARENA};
  printf("single-arena AnonHugePages: base(4K)=%ld kB huge=%ld kB of %zu kB\n",
         anon_huge_kb(&rb,1),anon_huge_kb(&rh,1),ARENA/1024);
  uint32_t*pc=perm(ARENA/65536,12345), *pp=perm(ARENA/4096,67890);
  // warm both
  (void)run_pattern(base,0,pc,pp); (void)run_pattern(huge,0,pc,pp);
  paired("arena stream",base,huge,0,pc,pp,rounds);
  paired("arena 64KiB-chunk-shuffled",base,huge,1,pc,pp,rounds);
  paired("arena 64B/page-shuffled x16",base,huge,2,pc,pp,rounds);
  printf("single-arena AnonHugePages after: base=%ld kB huge=%ld kB\n",
         anon_huge_kb(&rb,1),anon_huge_kb(&rh,1));
  munmap(base,ARENA); munmap(huge,ARENA); free(pc); free(pp);

  Frag fb,fh; frag_build(&fb,0); frag_build(&fh,1);
  printf("fragmented: allocs=%d total=%zu (expect 457668608) "
         "AnonHugePages base=%ld kB huge-advised=%ld kB of %zu kB\n",
         fb.n,fb.total,frag_huge_kb(&fb),frag_huge_kb(&fh),fb.total/1024);
  (void)frag_stream(&fb,0); (void)frag_stream(&fh,0);
  frag_paired("frag stream fwd", &fb,&fh,0,rounds);
  frag_paired("frag stream rev", &fb,&fh,1,rounds);
  printf("fragmented AnonHugePages after: base=%ld kB huge-advised=%ld kB\n",
         frag_huge_kb(&fb),frag_huge_kb(&fh));
  printf("ALL CHECKSUMS MATCH\n");
  return 0;
}
