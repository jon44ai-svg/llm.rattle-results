/* s582 Q5 integrate probe: resolved-table dispatch + quantize-once
 * fan-out vs direct r1 / per-call switch / per-tensor quantize.
 * Exactness (memcmp) gates before timing. Synthetic only. */
#define _POSIX_C_SOURCE 200809L
#include "cand.h"
#include "q5k.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t st;
static uint32_t lcg(void){st=st*1664525u+1013904223u;return st;}
static float lf(void){return (float)(lcg()>>8)/8388608.0f-1.0f;}
static uint16_t f16(float f){uint32_t b;memcpy(&b,&f,4);
  return (uint16_t)(((((b>>23)&0xffu)-112u)<<10)|((b>>13)&0x3ffu));}
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+t.tv_nsec*1e-9;}
static int cmpd(const void*a,const void*b){double d=*(const double*)a-*(const double*)b;return (d>0)-(d<0);}
static double med(double*v,int n){qsort(v,n,sizeof(double),cmpd);
  return n%2?v[n/2]:0.5*(v[n/2-1]+v[n/2]);}
static void loadavg(const char*w){FILE*f=fopen("/proc/loadavg","r");char b[128]="?";
  if(f){if(!fgets(b,sizeof b,f))strcpy(b,"?");fclose(f);}printf("loadavg %s: %s",w,b);}

/* --- integration layer under probe (mirrors engine Weight/resolve) --- */
typedef void (*MatvecFn)(const uint8_t*,const int8_t*,const float*,
                         const int32_t*,float*,int,int);
static void q5_r1(const uint8_t*w,const int8_t*q,const float*d,
                  const int32_t*s,float*y,int r,int c){
  q5k_matvec_cand(w,q,d,s,y,r,c,1);}
typedef struct{int type_id,rows,cols;const uint8_t*w;MatvecFn fn;} Weight;
/* rc: 0 ok, -1 type, -2 shape, -3 byte_size, -4 null. No partial write. */
static int resolve(Weight*out,int type_id,int rows,int cols,
                   const uint8_t*w,size_t byte_size){
  if(!w||!out)return -4;
  if(type_id!=Q5K_TYPE_ID)return -1;
  if(rows<=0||cols<=0||cols%Q5K_QK)return -2;
  if(byte_size!=(size_t)rows*(cols/Q5K_QK)*Q5K_BLOCK_BYTES)return -3;
  *out=(Weight){type_id,rows,cols,w,q5_r1};return 0;}
static void matvec_resolved(const Weight*W,const int8_t*q,const float*d,
                            const int32_t*s,float*y){
  W->fn(W->w,q,d,s,y,W->rows,W->cols);}
static int matvec_switch(int type_id,const uint8_t*w,const int8_t*q,
    const float*d,const int32_t*s,float*y,int r,int c){
  switch(type_id){case Q5K_TYPE_ID:q5_r1(w,q,d,s,y,r,c);return 0;
    default:return -1;}}

typedef struct{int rows,cols;uint8_t*w;float*x;int8_t*q;float*d;int32_t*sub;
               float*y0,*y1;Weight W;} Shape;
static void shape_init(Shape*s,int rows,int cols,uint32_t seed){
  s->rows=rows;s->cols=cols;int nb=cols/Q5K_QK;st=seed;
  size_t wb=(size_t)rows*nb*Q5K_BLOCK_BYTES;s->w=malloc(wb);
  for(size_t i=0;i<wb;i++)s->w[i]=(uint8_t)(lcg()>>24);
  for(int i=0;i<rows*nb;i++){uint8_t*blk=s->w+(size_t)i*Q5K_BLOCK_BYTES;
    uint16_t d=f16(0.0005f+0.0015f*(lf()*0.5f+0.5f));
    uint16_t dm=f16(0.0005f+0.0015f*(lf()*0.5f+0.5f));
    memcpy(blk,&d,2);memcpy(blk+2,&dm,2);}
  s->x=malloc(4*(size_t)cols);for(int i=0;i<cols;i++)s->x[i]=lf();
  s->q=malloc(cols);s->d=malloc(4*(size_t)nb);s->sub=malloc(4*(size_t)nb*8);
  q5k_quantize_act(s->x,s->q,s->d,s->sub,cols);
  s->y0=malloc(4*(size_t)rows);s->y1=malloc(4*(size_t)rows);
  if(resolve(&s->W,Q5K_TYPE_ID,rows,cols,s->w,wb)){puts("resolve FAIL");exit(1);}}
static void shape_free(Shape*s){free(s->w);free(s->x);free(s->q);free(s->d);
  free(s->sub);free(s->y0);free(s->y1);}

static int exact_shape(int rows,int cols,uint32_t seed){
  Shape s;shape_init(&s,rows,cols,seed);int rc=0;
  q5_r1(s.w,s.q,s.d,s.sub,s.y0,rows,cols);
  memset(s.y1,0xa5,4*(size_t)rows);
  matvec_resolved(&s.W,s.q,s.d,s.sub,s.y1);
  int a=memcmp(s.y0,s.y1,4*(size_t)rows)==0;
  memset(s.y1,0xa5,4*(size_t)rows);
  int sw=matvec_switch(13,s.w,s.q,s.d,s.sub,s.y1,rows,cols);
  int b=sw==0&&memcmp(s.y0,s.y1,4*(size_t)rows)==0;
  printf("exact %dx%d resolved=%s switch=%s\n",rows,cols,
         a?"IDENTICAL":"MISMATCH",b?"IDENTICAL":"MISMATCH");
  if(!a||!b)rc=1;
  shape_free(&s);return rc;}

static int reject_tests(void){
  uint8_t dummy[176]={0};Weight W;memset(&W,0x5a,sizeof W);Weight before=W;
  struct{const char*n;int got,want;} t[]={
    {"type12",resolve(&W,12,1,256,dummy,176),-1},
    {"type14",resolve(&W,14,1,256,dummy,176),-1},
    {"type99",resolve(&W,99,1,256,dummy,176),-1},
    {"cols1000",resolve(&W,13,1,1000,dummy,176),-2},
    {"rows0",resolve(&W,13,0,256,dummy,176),-2},
    {"cols0",resolve(&W,13,1,0,dummy,0),-2},
    {"bytes175",resolve(&W,13,1,256,dummy,175),-3},
    {"bytes352",resolve(&W,13,1,256,dummy,352),-3},
    {"nullw",resolve(&W,13,1,256,NULL,176),-4}};
  int rc=0;
  for(size_t i=0;i<sizeof t/sizeof*t;i++){
    printf("reject %-9s rc=%d want=%d %s\n",t[i].n,t[i].got,t[i].want,
           t[i].got==t[i].want?"ok":"FAIL");
    if(t[i].got!=t[i].want)rc=1;}
  int untouched=memcmp(&W,&before,sizeof W)==0;
  printf("reject no-partial-write %s\n",untouched?"ok":"FAIL");
  if(!untouched)rc=1;
  int ok=resolve(&W,13,2,512,dummy,2*2*176);
  printf("resolve valid rc=%d fn=%s\n",ok,W.fn==q5_r1?"q5_r1":"WRONG");
  if(ok||W.fn!=q5_r1)rc=1;
  return rc;}

/* paired bench: variants 0 direct,1 resolved,2 switch.
 * Fine interleaving (rotate per rep, accumulate) so shared-VM
 * contention hits all variants in the same time window. */
#define ROUNDS 15
static void bench_shape(int rows,int cols,int reps,uint32_t seed){
  Shape s;shape_init(&s,rows,cols,seed);
  double ratio1[ROUNDS],ratio2[ROUNDS],abs_[3][ROUNDS];
  volatile float sink=0;
  for(int r=0;r<ROUNDS;r++){
    double acc[3]={0,0,0};
    for(int i=0;i<reps;i++)for(int k=0;k<3;k++){int v=(k+i+r)%3;
      double a=now_s();
      if(v==0)q5_r1(s.w,s.q,s.d,s.sub,s.y0,rows,cols);
      else if(v==1)matvec_resolved(&s.W,s.q,s.d,s.sub,s.y0);
      else matvec_switch(13,s.w,s.q,s.d,s.sub,s.y0,rows,cols);
      acc[v]+=now_s()-a;sink+=s.y0[0];}
    ratio1[r]=acc[0]/acc[1];ratio2[r]=acc[0]/acc[2];
    for(int v=0;v<3;v++)abs_[v][r]=acc[v];}
  double ge=(double)rows*cols*reps/1e9,m[3];
  for(int v=0;v<3;v++)m[v]=med(abs_[v],ROUNDS);
  printf("bench %dx%d reps=%d [VM t1] direct %.2f resolved %.2f switch %.2f Gelem/s"
         " paired resolved/direct %.4f switch/direct %.4f sink=%g\n",
         rows,cols,reps,ge/m[0],ge/m[1],ge/m[2],med(ratio1,ROUNDS),med(ratio2,ROUNDS),sink);
  shape_free(&s);}

/* layer sim: q/k/v/o 1024x1024, gate/up 3072x1024, down 1024x3072.
 * Inputs: attn_in(1024)->qkv, o_in(1024)->o, mlp_in(1024)->gate/up,
 * down_in(3072)->down. Distinct-input quantizes=4, per-tensor=7.
 * (README H4 said 3; corrected here before timing: o has own input.) */
typedef struct{Shape q,k,v,o,gate,up,down;float*xo,*xdown;
  int8_t*qo,*qd;float*doo,*dd;int32_t*so,*sd;} Layer;
static void layer_init(Layer*L){
  shape_init(&L->q,1024,1024,11);shape_init(&L->k,1024,1024,12);
  shape_init(&L->v,1024,1024,13);shape_init(&L->o,1024,1024,14);
  shape_init(&L->gate,3072,1024,15);shape_init(&L->up,3072,1024,16);
  shape_init(&L->down,1024,3072,17);
  st=99;L->xo=malloc(4096);for(int i=0;i<1024;i++)L->xo[i]=lf();
  L->xdown=malloc(4*3072);for(int i=0;i<3072;i++)L->xdown[i]=lf();
  L->qo=malloc(1024);L->doo=malloc(16);L->so=malloc(128);
  L->qd=malloc(3072);L->dd=malloc(48);L->sd=malloc(384);}
static void quant(Shape*s){q5k_quantize_act(s->x,s->q,s->d,s->sub,s->cols);}
static void layer_run(Layer*L,int quantize_once,float*outs[7]){
  /* attn input = q.x shared by q/k/v; mlp input = gate.x shared gate/up */
  quant(&L->q);
  if(!quantize_once)q5k_quantize_act(L->q.x,L->k.q,L->k.d,L->k.sub,1024);
  matvec_resolved(&L->q.W,L->q.q,L->q.d,L->q.sub,outs[0]);
  matvec_resolved(&L->k.W,quantize_once?L->q.q:L->k.q,
                  quantize_once?L->q.d:L->k.d,quantize_once?L->q.sub:L->k.sub,outs[1]);
  if(!quantize_once)q5k_quantize_act(L->q.x,L->v.q,L->v.d,L->v.sub,1024);
  matvec_resolved(&L->v.W,quantize_once?L->q.q:L->v.q,
                  quantize_once?L->q.d:L->v.d,quantize_once?L->q.sub:L->v.sub,outs[2]);
  q5k_quantize_act(L->xo,L->qo,L->doo,L->so,1024);
  matvec_resolved(&L->o.W,L->qo,L->doo,L->so,outs[3]);
  quant(&L->gate);
  matvec_resolved(&L->gate.W,L->gate.q,L->gate.d,L->gate.sub,outs[4]);
  if(!quantize_once)q5k_quantize_act(L->gate.x,L->up.q,L->up.d,L->up.sub,1024);
  matvec_resolved(&L->up.W,quantize_once?L->gate.q:L->up.q,
                  quantize_once?L->gate.d:L->up.d,quantize_once?L->gate.sub:L->up.sub,outs[5]);
  q5k_quantize_act(L->xdown,L->qd,L->dd,L->sd,3072);
  matvec_resolved(&L->down.W,L->qd,L->dd,L->sd,outs[6]);}
static void bench_layer(void){
  Layer L;layer_init(&L);
  int rows[7]={1024,1024,1024,1024,3072,3072,1024};
  float*a[7],*b[7];for(int i=0;i<7;i++){a[i]=malloc(4*(size_t)rows[i]);b[i]=malloc(4*(size_t)rows[i]);}
  layer_run(&L,1,a);layer_run(&L,0,b);int rc=0;
  for(int i=0;i<7;i++){int same=memcmp(a[i],b[i],4*(size_t)rows[i])==0;
    printf("exact layer tensor%d quantize-once vs per-tensor %s\n",i,same?"IDENTICAL":"MISMATCH");
    if(!same)rc=1;}
  if(rc)exit(1);
  const int reps=30;double ratio[ROUNDS],abs_[2][ROUNDS];
  volatile float sink=0;
  for(int mode=0;mode<2;mode++)for(int i=0;i<3;i++)layer_run(&L,mode,a);
  for(int r=0;r<ROUNDS;r++){double acc[2]={0,0};
    for(int i=0;i<reps;i++)for(int k=0;k<2;k++){int mode=(k+i+r)%2;
      double s0=now_s();layer_run(&L,mode,a);acc[mode]+=now_s()-s0;
      sink+=a[0][0];}
    ratio[r]=acc[0]/acc[1];abs_[0][r]=acc[0];abs_[1][r]=acc[1];}
  double elems=4.0*1024*1024+2.0*3072*1024+1024.0*3072;
  double m0=med(abs_[0],ROUNDS),m1=med(abs_[1],ROUNDS);
  printf("bench layer-sim 7 matvecs %.2f Melem [VM t1] per-tensor %.3f ms/layer"
         " quantize-once %.3f ms/layer paired once/per-tensor %.4f"
         " (%.2f Gelem/s once) sink=%g\n",elems/1e6,
         m0/reps*1e3,m1/reps*1e3,med(ratio,ROUNDS),
         elems*reps/m1/1e9,sink);
  /* quantize-only cost for attribution */
  double s0=now_s();for(int i=0;i<20000;i++)quant(&L.q);
  printf("quantize 1024 elems: %.3f us each [VM t1]\n",(now_s()-s0)/20000*1e6);}

int main(void){
  loadavg("before");int rc=0;
  rc|=reject_tests();
  rc|=exact_shape(37,512,21);rc|=exact_shape(1,256,22);
  rc|=exact_shape(3072,1024,23);rc|=exact_shape(1024,3072,24);
  rc|=exact_shape(256,1024,25);
  if(rc){puts("EXACTNESS/REJECT GATE FAIL");return 1;}
  bench_shape(3072,1024,50,31);
  bench_shape(256,1024,200,32);
  bench_layer();
  loadavg("after");puts("ALL GATES PASS");return 0;}
