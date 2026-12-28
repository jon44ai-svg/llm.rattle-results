// s472 standalone C proxy: threshold-insertion vs binsert vs heap vs full-sort
// top-k over vocab 151936, contract desc logit / ties asc id. No engine code.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#define N 151936
#define GEN_TAIL 151631
#define NSETS 4
#define ROUNDS 9

static float logits[NSETS][3][N]; // [set][dist]
static int masked_[N];
static uint64_t rng_state;
static uint64_t rnd(void){ rng_state^=rng_state<<13; rng_state^=rng_state>>7; rng_state^=rng_state<<17; return rng_state; }
static double runif(void){ return (rnd()>>11)*(1.0/9007199254740992.0); }

static void gen(void){
  for(int i=0;i<N;i++) masked_[i] = (i>=GEN_TAIL) || (i%9973==5000);
  for(int s=0;s<NSETS;s++){
    rng_state = 0x9e3779b97f4a7c15ULL + 0x100000001b3ULL*(uint64_t)(s+1);
    for(int i=0;i<N;i++){
      double v=0; for(int j=0;j<6;j++) v+=runif(); v=(v-3.0)*1.4; // approx normal
      logits[s][0][i]=(float)v;
      logits[s][1][i]=(float)(floor(v*2.0)/2.0); // ties
      logits[s][2][i]=(float)(i*1e-4);           // ascending adversarial
    }
    for(int p=0;p<32;p++){ int idx=(int)(runif()*GEN_TAIL); logits[s][0][idx]+=(float)(8.0+6.0*runif()); }
    for(int d=0;d<3;d++) for(int i=0;i<N;i++) if(masked_[i]) logits[s][d][i]=1e30f;
  }
}

typedef struct { float v; int id; } Cand;
static Cand buf[8192], heapbuf[8192], allbuf[N];
static long long cnt_insert, cnt_moves, cnt_replace;

static int cmp_contract(const void*a,const void*b){
  const Cand*x=a,*y=b;
  if(x->v!=y->v) return x->v>y->v?-1:1;
  return x->id-y->id;
}

// threshold-select, linear shift (shipped algorithm shape)
static void sel_threshold(const float*L,int k,Cand*out){
  int filled=0; float thresh=0;
  for(int i=0;i<N;i++){
    if(masked_[i]) continue;
    float v=L[i];
    if(filled<k){
      int j=filled-1;
      while(j>=0 && buf[j].v < v){ buf[j+1]=buf[j]; j--; cnt_moves++; }
      buf[j+1].v=v; buf[j+1].id=i; filled++;
      if(filled==k) thresh=buf[k-1].v;
    } else if(v > thresh){
      cnt_insert++;
      int j=k-2;
      while(j>=0 && buf[j].v < v){ buf[j+1]=buf[j]; j--; cnt_moves++; }
      buf[j+1].v=v; buf[j+1].id=i; thresh=buf[k-1].v;
    }
  }
  memcpy(out,buf,sizeof(Cand)*k);
}
// threshold-select, binary search + memmove
static void sel_binsert(const float*L,int k,Cand*out){
  int filled=0; float thresh=0;
  for(int i=0;i<N;i++){
    if(masked_[i]) continue;
    float v=L[i];
    if(filled<k){
      int lo=0,hi=filled;
      while(lo<hi){ int mid=(lo+hi)/2; if(buf[mid].v < v) hi=mid; else lo=mid+1; }
      memmove(&buf[lo+1],&buf[lo],sizeof(Cand)*(filled-lo)); cnt_moves+=filled-lo;
      buf[lo].v=v; buf[lo].id=i; filled++;
      if(filled==k) thresh=buf[k-1].v;
    } else if(v > thresh){
      cnt_insert++;
      int lo=0,hi=k-1;
      while(lo<hi){ int mid=(lo+hi)/2; if(buf[mid].v < v) hi=mid; else lo=mid+1; }
      memmove(&buf[lo+1],&buf[lo],sizeof(Cand)*(k-1-lo)); cnt_moves+=k-1-lo;
      buf[lo].v=v; buf[lo].id=i; thresh=buf[k-1].v;
    }
  }
  memcpy(out,buf,sizeof(Cand)*k);
}
// partial heap: min-heap, root worst kept (lowest v, highest id on ties)
static int worse(Cand a,Cand b){ return a.v<b.v || (a.v==b.v && a.id>b.id); }
static void sel_heap(const float*L,int k,Cand*out){
  int filled=0;
  for(int i=0;i<N;i++){
    if(masked_[i]) continue;
    float v=L[i];
    if(filled<k){
      int j=filled++; heapbuf[j].v=v; heapbuf[j].id=i;
      while(j>0){ int p=(j-1)/2; if(!worse(heapbuf[j],heapbuf[p])) break;
        Cand t=heapbuf[j]; heapbuf[j]=heapbuf[p]; heapbuf[p]=t; j=p; }
    } else if(v > heapbuf[0].v){
      cnt_replace++;
      heapbuf[0].v=v; heapbuf[0].id=i;
      int j=0;
      for(;;){ int l=2*j+1,r=l+1,m=j;
        if(l<k && worse(heapbuf[l],heapbuf[m])) m=l;
        if(r<k && worse(heapbuf[r],heapbuf[m])) m=r;
        if(m==j) break;
        Cand t=heapbuf[j]; heapbuf[j]=heapbuf[m]; heapbuf[m]=t; j=m; }
    }
  }
  memcpy(out,heapbuf,sizeof(Cand)*k);
  qsort(out,k,sizeof(Cand),cmp_contract);
}
static void sel_fullsort(const float*L,int k,Cand*out){
  int m=0;
  for(int i=0;i<N;i++){ if(masked_[i]) continue; allbuf[m].v=L[i]; allbuf[m].id=i; m++; }
  qsort(allbuf,m,sizeof(Cand),cmp_contract);
  memcpy(out,allbuf,sizeof(Cand)*k);
}

typedef void (*SelFn)(const float*,int,Cand*);
static SelFn fns[4]={sel_threshold,sel_binsert,sel_heap,sel_fullsort};
static const char* names[4]={"threshold","binsert","heap","fullsort"};
static const char* dists[3]={"normal","ties","ascending"};
static int ks[]={20,64,128,256,512,1024,4096};
#define NKS 7

static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  return ts.tv_sec*1e3+ts.tv_nsec*1e-6; }
static int cmp_d(const void*a,const void*b){ double x=*(double*)a,y=*(double*)b; return x<y?-1:x>y?1:0; }
static double median(double*a,int n){ qsort(a,n,sizeof(double),cmp_d); return a[n/2]; }



static int single_main(int f,int k,int reps){
  gen(); static Cand out[8192];
  for(int r=0;r<reps;r++){
    double t0=now_ms(); fns[f](logits[r%NSETS][0],k,out); double dt=now_ms()-t0;
    printf("%s k=%d rep=%d %.3fms top=%d\n",names[f],k,r,dt,out[0].id);
  }
  return 0;
}
static int curve_main(void){
  gen();
  static Cand out[8192];
  int cks[]={128,256,512,1024,2048,4096}; int nck=6;
  int R=31;
  static double t[6][3][31];
  for(int r=0;r<R;r++){
    int s=r%NSETS;
    for(int o=0;o<nck;o++){
      int ki=(o+r)%nck, k=cks[ki];
      for(int oo=0;oo<3;oo++){
        int f=(oo+r+ki)%3;
        double t0=now_ms(); fns[f](logits[s][0],k,out); t[ki][f][r]=now_ms()-t0;
        if(out[0].id<0) printf("x");
      }
    }
  }
  printf("CURVE normal interleaved-across-k rounds=%d median ms, paired x vs threshold\n",R);
  for(int ki=0;ki<nck;ki++){
    printf("  normal k=%d",cks[ki]);
    for(int f=0;f<3;f++){
      double tmp[31],rr[31];
      for(int r=0;r<R;r++){ tmp[r]=t[ki][f][r]; rr[r]=t[ki][0][r]/t[ki][f][r]; }
      double med=median(tmp,R); printf(" %s=min%.3f/p25%.3f/med%.3fms(pairedx%.2f)",names[f],tmp[0],tmp[R/4],med,median(rr,R));
    }
    printf("\n");
  }
  return 0;
}
int main(int argc,char**argv){
  if(argc>1 && !strcmp(argv[1],"curve")) return curve_main();
  if(argc>4 && !strcmp(argv[1],"single")) return single_main(atoi(argv[2]),atoi(argv[3]),atoi(argv[4]));
  gen();
  static Cand ref[8192], out[8192];
  long long bad=0, checked=0;
  // exactness
  for(int d=0;d<3;d++) for(int s=0;s<NSETS;s++) for(int ki=0;ki<NKS;ki++){
    int k=ks[ki];
    sel_fullsort(logits[s][d],k,ref);
    for(int f=0;f<3;f++){
      fns[f](logits[s][d],k,out);
      for(int j=0;j<k;j++){ checked++;
        if(out[j].id!=ref[j].id || memcmp(&out[j].v,&ref[j].v,4)) bad++; }
    }
  }
  printf("EXACT bad=%lld checked=%lld %s\n",bad,checked,bad?"FAIL":"ALL EXACT");
  // instrumented counts, set 0
  printf("COUNTS set0: dist k inserts moves replacements\n");
  for(int d=0;d<3;d++) for(int ki=0;ki<NKS;ki++){
    int k=ks[ki];
    cnt_insert=cnt_moves=cnt_replace=0; sel_threshold(logits[0][d],k,out);
    long long ins=cnt_insert,mv=cnt_moves;
    cnt_insert=cnt_moves=cnt_replace=0; sel_heap(logits[0][d],k,out);
    printf("  %s k=%d inserts=%lld moves=%lld heap_repl=%lld\n",dists[d],k,ins,mv,cnt_replace);
  }
  // timing: variants 0..2 all k; fullsort only k=256,1024 (flat in k, H6)
  printf("TIMING median ms/call, paired ratio vs threshold (same round), rounds=%d\n",ROUNDS);
  for(int d=0;d<3;d++) for(int ki=0;ki<NKS;ki++){
    int k=ks[ki];
    int nf = (k==256||k==1024)?4:3;
    static double t[4][ROUNDS];
    for(int r=0;r<ROUNDS;r++){
      int s=r%NSETS;
      for(int o=0;o<nf;o++){
        int f=(o+r)%nf;
        double t0=now_ms(); fns[f](logits[s][d],k,out); t[f][r]=now_ms()-t0;
        if(out[0].id<0) printf("x"); // defeat DCE paranoia
      }
    }
    double med[4], ratio[4];
    for(int f=0;f<nf;f++){ double tmp[ROUNDS]; memcpy(tmp,t[f],sizeof tmp); med[f]=median(tmp,ROUNDS); }
    for(int f=0;f<nf;f++){ double rr[ROUNDS]; for(int r=0;r<ROUNDS;r++) rr[r]=t[0][r]/t[f][r]; ratio[f]=median(rr,ROUNDS); }
    printf("  %s k=%d",dists[d],k);
    for(int f=0;f<nf;f++) printf(" %s=%.3fms(x%.2f)",names[f],med[f],ratio[f]);
    printf("\n"); fflush(stdout);
  }
  return bad?1:0;
}
