// s138: per-dispatch sync cost shapes for decode threading.
// Variants: spin-gen (atomic generation, ggml/engine-threaded2 style),
// pthread_barrier pair, condvar park/wake, spawn-per-dispatch.
// Main + (T-1) workers pinned to cpus 1,3,0,2 (distinct L2 pairs first).
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <unistd.h>

static int T = 2;
static const int CPUS[4] = {1, 3, 0, 2};
static volatile uint64_t sink;
static long work_iters; // calibrated busy-work per dispatch (per thread share)

static uint64_t now_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (uint64_t)ts.tv_sec*1000000000ull+ts.tv_nsec; }
static void pin(int idx){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(CPUS[idx%4],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); }
static void work(void){ uint64_t a=sink; for(long i=0;i<work_iters;i++) a=a*6364136223846793005ull+1; sink=a; }

// ---- spin-gen ----
static atomic_uint gen, done_cnt;
static atomic_int stop_flag;
static void* spin_worker(void* arg){ pin((long)arg);
  unsigned seen=0;
  while(!atomic_load_explicit(&stop_flag,memory_order_relaxed)){
    unsigned g=atomic_load_explicit(&gen,memory_order_acquire);
    if(g==seen){ __builtin_ia32_pause(); continue; }
    seen=g; work();
    atomic_fetch_add_explicit(&done_cnt,1,memory_order_release);
  } return NULL; }

// ---- barrier ----
static pthread_barrier_t bar;
static void* bar_worker(void* arg){ pin((long)arg);
  for(;;){
    pthread_barrier_wait(&bar); if(atomic_load(&stop_flag)) break;
    work(); pthread_barrier_wait(&bar);
  } return NULL; }

// ---- condvar ----
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv_work=PTHREAD_COND_INITIALIZER, cv_done=PTHREAD_COND_INITIALIZER;
static unsigned cv_gen; static int cv_done_cnt;
static void* cv_worker(void* arg){ pin((long)arg); unsigned seen=0;
  pthread_mutex_lock(&mu);
  while(!atomic_load(&stop_flag)){
    while(cv_gen==seen && !atomic_load(&stop_flag)) pthread_cond_wait(&cv_work,&mu);
    if(atomic_load(&stop_flag)) break;
    seen=cv_gen; pthread_mutex_unlock(&mu); work(); pthread_mutex_lock(&mu);
    if(++cv_done_cnt==T-1) pthread_cond_signal(&cv_done);
  }
  pthread_mutex_unlock(&mu); return NULL; }

// ---- spawn ----
static void* spawn_fn(void* a){ (void)a; work(); return NULL; }

static double bench_spin(int reps){
  atomic_store(&stop_flag,0); atomic_store(&gen,0); atomic_store(&done_cnt,0);
  pthread_t th[7]; for(int i=1;i<T;i++) pthread_create(&th[i],NULL,spin_worker,(void*)(long)i);
  usleep(20000);
  uint64_t t0=now_ns();
  for(int r=0;r<reps;r++){
    atomic_store_explicit(&done_cnt,0,memory_order_relaxed);
    atomic_fetch_add_explicit(&gen,1,memory_order_release);
    work();
    while(atomic_load_explicit(&done_cnt,memory_order_acquire)<(unsigned)(T-1)) __builtin_ia32_pause();
  }
  uint64_t t1=now_ns();
  atomic_store(&stop_flag,1); atomic_fetch_add(&gen,1);
  for(int i=1;i<T;i++) pthread_join(th[i],NULL);
  return (double)(t1-t0)/reps;
}
static double bench_bar(int reps){
  atomic_store(&stop_flag,0); pthread_barrier_init(&bar,NULL,T);
  pthread_t th[7]; for(int i=1;i<T;i++) pthread_create(&th[i],NULL,bar_worker,(void*)(long)i);
  usleep(20000);
  uint64_t t0=now_ns();
  for(int r=0;r<reps;r++){ pthread_barrier_wait(&bar); work(); pthread_barrier_wait(&bar); }
  uint64_t t1=now_ns();
  atomic_store(&stop_flag,1); pthread_barrier_wait(&bar);
  for(int i=1;i<T;i++) pthread_join(th[i],NULL);
  pthread_barrier_destroy(&bar);
  return (double)(t1-t0)/reps;
}
static double bench_cv(int reps){
  atomic_store(&stop_flag,0); cv_gen=0; cv_done_cnt=0;
  pthread_t th[7]; for(int i=1;i<T;i++) pthread_create(&th[i],NULL,cv_worker,(void*)(long)i);
  usleep(20000);
  uint64_t t0=now_ns();
  for(int r=0;r<reps;r++){
    pthread_mutex_lock(&mu); cv_done_cnt=0; cv_gen++;
    pthread_cond_broadcast(&cv_work); pthread_mutex_unlock(&mu);
    work();
    pthread_mutex_lock(&mu);
    while(cv_done_cnt<T-1) pthread_cond_wait(&cv_done,&mu);
    pthread_mutex_unlock(&mu);
  }
  uint64_t t1=now_ns();
  pthread_mutex_lock(&mu); atomic_store(&stop_flag,1); cv_gen++;
  pthread_cond_broadcast(&cv_work); pthread_mutex_unlock(&mu);
  for(int i=1;i<T;i++) pthread_join(th[i],NULL);
  return (double)(t1-t0)/reps;
}
static double bench_spawn(int reps){
  uint64_t t0=now_ns();
  for(int r=0;r<reps;r++){
    pthread_t th[7];
    for(int i=1;i<T;i++) pthread_create(&th[i],NULL,spawn_fn,NULL);
    work();
    for(int i=1;i<T;i++) pthread_join(th[i],NULL);
  }
  return (double)(now_ns()-t0)/reps;
}
static int cmpd(const void*a,const void*b){ double x=*(double*)a,y=*(double*)b; return x<y?-1:x>y; }
int main(int argc,char**argv){
  if(argc>1) T=atoi(argv[1]);
  pin(0);
  // calibrate work_iters for target us (single thread, this cpu)
  const long targets_us[]={0,25,75};
  printf("threads=%d loadavg: ",T); fflush(stdout); system("cut -d' ' -f1-3 /proc/loadavg");
  for(int ti=0;ti<3;ti++){
    long us=targets_us[ti];
    if(us==0) work_iters=0;
    else { work_iters=1000000; uint64_t t0=now_ns(); work(); uint64_t dt=now_ns()-t0;
           work_iters=(long)((double)us*1000.0/dt*1000000.0); }
    int reps = us==0?5000:(us==25?2000:1000);
    if(T>2) reps/=2;
    double (*fns[4])(int)={bench_spin,bench_bar,bench_cv,bench_spawn};
    const char* names[4]={"spin-gen","barrier","condvar","spawn"};
    double res[4][7];
    for(int round=0;round<7;round++)
      for(int k=0;k<4;k++){ int v=(k+round)%4; // rotate order, paired rounds
        res[v][round]=fns[v](v==3?reps/20+10:reps); }
    printf("work_target_us=%ld iters=%ld reps=%d\n",us,work_iters,reps);
    for(int v=0;v<4;v++){ double s[7]; memcpy(s,res[v],sizeof s); qsort(s,7,sizeof(double),cmpd);
      printf("  %-9s median %9.0f ns/dispatch  min %9.0f  max %9.0f\n",names[v],s[3],s[0],s[6]); }
  }
  printf("sink=%llu\n",(unsigned long long)sink);
  return 0;
}
