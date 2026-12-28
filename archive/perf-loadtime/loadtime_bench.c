// s158: load-time parallel pread of tensor sections.
// Engine-v17 default load is serial: repack_stream preads each tensor
// in row-groups (64 Q4 rows / 32 Q6 rows, tens of KiB) and repacks
// scalar-ly, one tensor at a time. This bench asks how much of load
// time parallel pread (+ parallel repack-sim) could remove.
// Variants: threads {1,2,4} x {pread-only, pread+repack-sim},
// phases {warm page cache, cold (posix_fadvise DONTNEED evict before
// every sample)}. Interleaved rounds, rotated variant order, paired
// ratio vs serial same mode+phase. Checksum over the arena after
// every sample (untimed) must match across thread counts.
// Sections: data section split into T contiguous 64 KiB-aligned
// ranges; each thread preads its range in 64 KiB chunks (engine
// row-group scale) into its slice of one arena. Repack-sim =
// in-place nibble-swap transform per chunk right after its pread
// (few ops/byte + write-back; a floor for real repack CPU, which
// also expands 390 MB -> 458 MB).
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const char *MODEL_DEFAULT =
    "/home/hatch/workspace/models/Qwen3-0.6B-Q4_K_M.gguf";
// Qwen3-0.6B Q4_K_M: file 396705472 B, data section 390753280 B
// (engine-v17 bench.txt orig-drop arena), so data_start below.
static const off_t DATA_OFF = 5952192;
static const size_t DATA_LEN = 390753280;
static const size_t CHUNK = 65536;

static int fd;
static uint8_t *arena;
static pthread_barrier_t barrier;

typedef struct { int idx, threads, sim, cpu; } Job;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *worker(void *arg) {
    Job *j = arg;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(j->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    size_t unit = (DATA_LEN / j->threads + CHUNK - 1) / CHUNK * CHUNK;
    size_t begin = unit * j->idx;
    size_t end = begin + unit; if (end > DATA_LEN) end = DATA_LEN;
    pthread_barrier_wait(&barrier);
    for (size_t off = begin; off < end; off += CHUNK) {
        size_t n = end - off < CHUNK ? end - off : CHUNK;
        size_t done = 0;
        while (done < n) {
            ssize_t r = pread(fd, arena + off + done, n - done,
                              DATA_OFF + (off_t)(off + done));
            if (r <= 0) { perror("pread"); exit(1); }
            done += (size_t)r;
        }
        if (j->sim) {
            uint8_t *p = arena + off;
            for (size_t i = 0; i < n; i++) {
                uint8_t b = p[i];
                p[i] = (uint8_t)(((b & 0x0f) << 4) | (b >> 4));
            }
        }
    }
    return NULL;
}

static const int CPUS[4] = {3, 1, 2, 0}; // t2 = distinct L2 pairs

static double run_variant(int threads, int sim) {
    pthread_barrier_init(&barrier, NULL, threads + 1);
    pthread_t th[4]; Job jobs[4];
    for (int i = 0; i < threads; i++) {
        jobs[i] = (Job){i, threads, sim, CPUS[i]};
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    double t0 = now_s();
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;
    pthread_barrier_destroy(&barrier);
    return dt;
}

static uint64_t checksum(void) {
    uint64_t s = 1469598103934665603ull;
    const uint64_t *w = (const uint64_t *)arena;
    for (size_t i = 0; i < DATA_LEN / 8; i++) { s ^= w[i]; s *= 1099511628211ull; }
    return s;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof *v, cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : MODEL_DEFAULT;
    fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    if (st.st_size != DATA_OFF + (off_t)DATA_LEN) {
        fprintf(stderr, "size %lld != expected %lld\n",
                (long long)st.st_size, (long long)(DATA_OFF + (off_t)DATA_LEN));
        return 1;
    }
    arena = aligned_alloc(4096, DATA_LEN);
    if (!arena) { perror("alloc"); return 1; }
    memset(arena, 0, DATA_LEN); // fault in once, untimed
    FILE *la = fopen("/proc/loadavg", "r");
    char labuf[128] = "?";
    if (la) { if (!fgets(labuf, sizeof labuf, la)) labuf[0] = '?'; fclose(la); }
    printf("model=%s data_off=%lld data_len=%zu chunk=%zu loadavg=%s",
           path, (long long)DATA_OFF, DATA_LEN, CHUNK, labuf);

    // variants: idx = sim*3 + ti, ti in {0,1,2} -> threads {1,2,4}
    const int THREADS[3] = {1, 2, 4};
    struct { const char *name; int cold, rounds; } phases[2] = {
        {"warm", 0, 5}, {"cold", 1, 3}};
    uint64_t expect[2] = {0, 0};
    int bad = 0;
    for (int ph = 0; ph < 2; ph++) {
        int R = phases[ph].rounds;
        double times[6][8], ratios[6][8];
        for (int round = 0; round < R; round++) {
            for (int k = 0; k < 6; k++) {
                int v = (k + round) % 6; // rotate order each round
                int sim = v / 3, ti = v % 3;
                if (phases[ph].cold)
                    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                times[v][round] = run_variant(THREADS[ti], sim);
                uint64_t cs = checksum();
                if (!expect[sim]) expect[sim] = cs;
                if (cs != expect[sim]) {
                    printf("CHECKSUM MISMATCH phase=%s sim=%d t=%d\n",
                           phases[ph].name, sim, THREADS[ti]);
                    bad = 1;
                }
            }
            for (int v = 0; v < 6; v++)
                ratios[v][round] = times[(v / 3) * 3][round] / times[v][round];
            printf("%s round %d:", phases[ph].name, round);
            for (int v = 0; v < 6; v++)
                printf(" %s-t%d=%.3fs", v / 3 ? "sim" : "raw",
                       THREADS[v % 3], times[v][round]);
            printf("\n"); fflush(stdout);
        }
        for (int v = 0; v < 6; v++) {
            double tcopy[8], rcopy[8];
            memcpy(tcopy, times[v], sizeof tcopy);
            memcpy(rcopy, ratios[v], sizeof rcopy);
            double med = median(tcopy, R), rmed = median(rcopy, R);
            printf("RESULT phase=%s mode=%s threads=%d label=[VM t%d] "
                   "median_s=%.3f GBps=%.2f paired_ratio_vs_serial=%.3f\n",
                   phases[ph].name, v / 3 ? "pread+sim" : "pread-only",
                   THREADS[v % 3], THREADS[v % 3], med,
                   DATA_LEN / med / 1e9, rmed);
        }
    }
    printf("checksum_raw=%016llx checksum_sim=%016llx %s\n",
           (unsigned long long)expect[0], (unsigned long long)expect[1],
           bad ? "MISMATCH" : "ALL CHECKSUMS MATCH");
    return bad;
}
