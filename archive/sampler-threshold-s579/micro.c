// s579: threshold-select vs full-sort fallback vs heap, k past 256 cap.
// Vocab 151936, mask = shipped generatable pattern approx (tail masked).
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { N=151936, SETS=4, ROUNDS=9, MAXK=2048 };
typedef struct { float v; int id; } Cand;
static uint64_t rs=0x5795795795795795ULL;
static uint64_t rn(void){uint64_t x=rs;x^=x>>12;x^=x<<25;x^=x>>27;rs=x;return x*0x2545f4914f6cdd1dULL;}
static double uni(void){return (double)(rn()>>40)/16777216.0;}
static int cmp_desc(const void*a,const void*b){const Cand*x=a,*y=b;if(x->v!=y->v)return x->v>y->v?-1:1;return (x->id>y->id)-(x->id<y->id);}
static void full_sort(const float*L,const uint8_t*M,int k,Cand*sc,Cand*out){int m=0;for(int i=0;i<N;i++)if(M[i])sc[m++]=(Cand){L[i],i};qsort(sc,m,sizeof(Cand),cmp_desc);memcpy(out,sc,k*sizeof(Cand));}
static void threshold(const float*L,const uint8_t*M,int k,Cand*out){
 int m=0,i=0;while(m<k&&i<N){if(M[i])out[m++]=(Cand){L[i],i};i++;}
 for(int a=1;a<m;a++){Cand c=out[a];int p=a;while(p>0&&c.v>out[p-1].v){out[p]=out[p-1];p--;}out[p]=c;}
 if(m<k)return; float th=out[k-1].v;
 for(;i<N;i++){if(M[i]&&L[i]>th){float v=L[i];int p=k-1;while(p>0&&v>out[p-1].v){out[p]=out[p-1];p--;}out[p]=(Cand){v,i};th=out[k-1].v;}}}
static int worse(Cand a,Cand b){return a.v<b.v||(a.v==b.v&&a.id>b.id);}
static void heap_sel(const float*L,const uint8_t*M,int k,Cand*out){
 int m=0,i=0;while(m<k){if(M[i])out[m++]=(Cand){L[i],i};i++;}
 for(int j=k/2-1;j>=0;j--){int x=j;for(;;){int l=2*x+1,r=l+1,w=x;if(l<k&&worse(out[l],out[w]))w=l;if(r<k&&worse(out[r],out[w]))w=r;if(w==x)break;Cand t=out[x];out[x]=out[w];out[w]=t;x=w;}}
 for(;i<N;i++){if(!M[i])continue;Cand c={L[i],i};if(c.v>out[0].v||(c.v==out[0].v&&c.id<out[0].id)){out[0]=c;int x=0;for(;;){int l=2*x+1,r=l+1,w=x;if(l<k&&worse(out[l],out[w]))w=l;if(r<k&&worse(out[r],out[w]))w=r;if(w==x)break;Cand t=out[x];out[x]=out[w];out[w]=t;x=w;}}}
 qsort(out,k,sizeof(Cand),cmp_desc);}
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static int cmp_d(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(void){
 static float logits[SETS][N]; static uint8_t mask[N];
 for(int i=0;i<N;i++)mask[i]=(i<151643||i==151645)?1:0;
 const char*dn[]={"normal","ties","ascending"};
 int ks[]={256,300,512,1024,2048};
 for(int d=0;d<3;d++){
  for(int s=0;s<SETS;s++)for(int i=0;i<N;i++){
   if(d==0){double u1=uni()+1e-9,u2=uni();logits[s][i]=(float)(sqrt(-2*log(u1))*cos(6.283185307*u2)*2.0+(uni()<0.001?8.0:0));}
   else if(d==1)logits[s][i]=(float)((int)(uni()*20)*0.5);
   else logits[s][i]=(float)i*0.001f+(float)s;
   if(!mask[i])logits[s][i]=1e30f;}
  for(int ki=0;ki<5;ki++){int k=ks[ki];
   Cand *sc=malloc(N*sizeof(Cand)),*ref=malloc(MAXK*sizeof(Cand)),*out=malloc(MAXK*sizeof(Cand));
   int bad=0;
   for(int s=0;s<SETS;s++){full_sort(logits[s],mask,k,sc,ref);threshold(logits[s],mask,k,out);
     for(int j=0;j<k;j++)if(out[j].id!=ref[j].id||memcmp(&out[j].v,&ref[j].v,4))bad++;
     heap_sel(logits[s],mask,k,out);
     for(int j=0;j<k;j++)if(out[j].id!=ref[j].id||memcmp(&out[j].v,&ref[j].v,4))bad++;}
   double tf[ROUNDS],tt[ROUNDS],th[ROUNDS];
   for(int r=0;r<ROUNDS;r++){int s=r%SETS;
     // rotate order by round
     for(int o=0;o<3;o++){int v=(o+r)%3;double t0=now_ms();
       if(v==0){full_sort(logits[s],mask,k,sc,out);tf[r]=now_ms()-t0;}
       else if(v==1){threshold(logits[s],mask,k,out);tt[r]=now_ms()-t0;}
       else{heap_sel(logits[s],mask,k,out);th[r]=now_ms()-t0;}}}
   qsort(tf,ROUNDS,8,cmp_d);qsort(tt,ROUNDS,8,cmp_d);qsort(th,ROUNDS,8,cmp_d);
   printf("%-9s k=%-5d bad=%d fullsort_med=%.3fms threshold_med=%.3fms heap_med=%.3fms speedup_thr=%.1fx heap=%.1fx\n",
     dn[d],k,bad,tf[ROUNDS/2],tt[ROUNDS/2],th[ROUNDS/2],tf[ROUNDS/2]/tt[ROUNDS/2],tf[ROUNDS/2]/th[ROUNDS/2]);
   fflush(stdout);free(sc);free(ref);free(out);}}
 printf("ALL DONE\n");return 0;}
