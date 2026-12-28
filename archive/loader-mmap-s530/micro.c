// s530 loader mmap price micro. One arm per process (clean RSS/HWM).
// usage: micro <arm> <model.gguf> <data_start> <data_len>
// arms: pread_zero pread_nozero mmap_touch mmap_populate mmap_lazy
#define _GNU_SOURCE
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}
static uint64_t stream_sum(const unsigned char *p, size_t n) {
  const uint64_t *w = (const uint64_t *)p; size_t m = n / 8;
  uint64_t a = 0, b = 0, c = 0, d = 0;
  for (size_t i = 0; i + 4 <= m; i += 4) {
    a += w[i]; b += w[i+1]; c += w[i+2]; d += w[i+3];
  }
  return a + b * 3 + c * 5 + d * 7;
}
static long status_kb(const char *key) {
  FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
  size_t k = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, k)) { v = strtol(line + k, NULL, 10); break; }
  fclose(f); return v;
}
static void smaps(long *pss, long *priv, long *shared) {
  *pss = *priv = *shared = -1;
  FILE *f = fopen("/proc/self/smaps_rollup", "r"); char line[256];
  while (fgets(line, sizeof line, f)) {
    if (!strncmp(line, "Pss:", 4)) *pss = strtol(line + 4, NULL, 10);
    else if (!strncmp(line, "Private_Clean:", 14)) *priv = strtol(line + 14, NULL, 10);
    else if (!strncmp(line, "Private_Dirty:", 14)) *priv += strtol(line + 14, NULL, 10);
    else if (!strncmp(line, "Shared_Clean:", 13)) *shared = strtol(line + 13, NULL, 10);
    else if (!strncmp(line, "Shared_Dirty:", 13)) *shared += strtol(line + 13, NULL, 10);
  }
  fclose(f);
}
int main(int argc, char **argv) {
  const char *arm = argv[1], *path = argv[2];
  size_t data_start = strtoull(argv[3], NULL, 10);
  size_t data_len = strtoull(argv[4], NULL, 10);
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  off_t file_len = lseek(fd, 0, SEEK_END);
  long rss0 = status_kb("VmRSS:");
  double t0 = now_s(), t_map, t_load, t_stream2 = -1, t_drop;
  uint64_t sum = 0; unsigned char *base = NULL; size_t map_len = 0;
  int is_mmap = !strncmp(arm, "mmap", 4);
  if (is_mmap) {
    int flags = MAP_PRIVATE;
    if (!strcmp(arm, "mmap_populate")) flags |= MAP_POPULATE;
    base = mmap(NULL, file_len, PROT_READ, flags, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    map_len = file_len; t_map = now_s() - t0;
    double t1 = now_s();
    if (!strcmp(arm, "mmap_lazy")) sum = stream_sum(base, 4096);
    else sum = stream_sum(base + data_start, data_len);
    t_load = now_s() - t1;
    if (strcmp(arm, "mmap_lazy")) {
      t1 = now_s(); sum += stream_sum(base + data_start, data_len);
      t_stream2 = now_s() - t1;
    }
  } else {
    base = mmap(NULL, data_len, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) { perror("mmap anon"); return 1; }
    map_len = data_len; t_map = now_s() - t0;
    double t1 = now_s();
    if (!strcmp(arm, "pread_zero")) memset(base, 0, data_len);
    size_t done = 0;
    while (done < data_len) {
      ssize_t r = pread(fd, base + done, data_len - done, data_start + done);
      if (r <= 0) { perror("pread"); return 1; }
      done += r;
    }
    t_load = now_s() - t1;
    sum = stream_sum(base, data_len);
    t1 = now_s(); sum += stream_sum(base, data_len);
    t_stream2 = now_s() - t1;
  }
  long rss = status_kb("VmRSS:"), hwm = status_kb("VmHWM:");
  long pss, priv, shared; smaps(&pss, &priv, &shared);
  struct rusage ru; getrusage(RUSAGE_SELF, &ru);
  double t1 = now_s(); munmap(base, map_len); t_drop = now_s() - t1;
  long rss_after = status_kb("VmRSS:");
  printf("arm=%s t_map=%.4f t_load=%.4f t_stream2=%.4f t_drop=%.4f "
         "sum=%016" PRIx64 " rss0_kb=%ld rss_kb=%ld hwm_kb=%ld "
         "pss_kb=%ld private_kb=%ld shared_kb=%ld minflt=%ld "
         "rss_after_kb=%ld base_mod32=%zu\n",
         arm, t_map, t_load, t_stream2, t_drop, sum, rss0, rss, hwm,
         pss, priv, shared, ru.ru_minflt, rss_after,
         (size_t)((uintptr_t)base % 32));
  return 0;
}
