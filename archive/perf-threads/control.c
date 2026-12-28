#include <pthread.h>
#include <stdio.h>
#include <time.h>
static void* noop(void*p){return 0;}
static pthread_barrier_t bar; static int reps;
static void* barwork(void*p){for(int i=0;i<reps;i++){pthread_barrier_wait(&bar);pthread_barrier_wait(&bar);}return 0;}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
int main(){
 for(int n=1;n<=8;n*=2){
  reps=2000; double t0=now();
  for(int r=0;r<reps;r++){pthread_t th[8];for(int i=1;i<n;i++)pthread_create(&th[i],0,noop,0);for(int i=1;i<n;i++)pthread_join(th[i],0);}
  double spawn=(now()-t0)/reps*1e6;
  double barr=0;
  if(n>1){pthread_barrier_init(&bar,0,n);pthread_t th[8];t0=now();for(int i=1;i<n;i++)pthread_create(&th[i],0,barwork,0);for(int i=0;i<reps;i++){pthread_barrier_wait(&bar);pthread_barrier_wait(&bar);}for(int i=1;i<n;i++)pthread_join(th[i],0);barr=(now()-t0)/reps*1e6;pthread_barrier_destroy(&bar);}
  printf("C control threads=%d empty_spawn_join_us=%.2f empty_barrier_pair_us=%.2f\n",n,spawn,barr);
 }
}
