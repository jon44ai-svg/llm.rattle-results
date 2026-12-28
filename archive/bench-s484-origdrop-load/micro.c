// s484 arena-phase microprobe: zero+pread vs pread-only vs pread x4 vs munmap.
// Data section approximated as last ARENA bytes of the GGUF (pagecache-warm).
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
static const char *PATH;
static long FSIZE, ARENA = 391000000L; // ~data_len; exact value printed by engine arena_bytes
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
static void pread_full(int fd, char *buf, long off, long len) {
  long done = 0;
  while (done < len) { ssize_t n = pread(fd, buf + done, len - done, off + done); if (n <= 0) { perror("pread"); exit(1); } done += n; }
}
typedef struct { int fd; char *buf; long off, len; } Job;
static void *worker(void *p) { Job *j = p; pread_full(j->fd, j->buf, j->off, j->len); return NULL; }

int main(int argc, char **argv) {
  PATH = argv[1]; if (argc > 2) ARENA = atol(argv[2]);
  int fd = open(PATH, O_RDONLY); if (fd < 0) { perror("open"); return 1; }
  FSIZE = lseek(fd, 0, SEEK_END);
  long off = FSIZE - ARENA;
  printf("file=%ld arena=%ld off=%ld\n", FSIZE, ARENA, off);
  // warm pagecache
  { char *b = mmap(NULL, ARENA, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    pread_full(fd, b, off, ARENA); munmap(b, ARENA); }
  const char *names[4] = {"zero+pread", "pread-only", "pread-x4", "munmap-touched"};
  for (int variant = 0; variant < 4; variant++) {
    double ts[5];
    for (int rep = 0; rep < 5; rep++) {
      char *b = mmap(NULL, ARENA, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (b == MAP_FAILED) { perror("mmap"); return 1; }
      double t0 = now_s();
      if (variant == 0) { memset(b, 0, ARENA); pread_full(fd, b, off, ARENA); }
      else if (variant == 1) { pread_full(fd, b, off, ARENA); }
      else if (variant == 2) {
        pthread_t th[4]; Job jobs[4]; long chunk = ARENA / 4;
        for (int i = 0; i < 4; i++) {
          long len = (i == 3) ? ARENA - 3 * chunk : chunk;
          jobs[i] = (Job){fd, b + i * chunk, off + i * chunk, len};
          pthread_create(&th[i], NULL, worker, &jobs[i]);
        }
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
      } else { // munmap only: touch first (untimed), then time teardown
        pread_full(fd, b, off, ARENA); t0 = now_s(); munmap(b, ARENA);
        ts[rep] = now_s() - t0; continue;
      }
      ts[rep] = now_s() - t0;
      munmap(b, ARENA);
    }
    qsort(ts, 5, sizeof(double), cmp);
    printf("%-15s median=%.4fs reps=", names[variant], ts[2]);
    for (int i = 0; i < 5; i++) printf("%.4f ", ts[i]);
    printf("loadavg="); fflush(stdout); system("cut -d' ' -f1-3 /proc/loadavg");
  }
  return 0;
}
