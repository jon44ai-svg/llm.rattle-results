/* roofline.c — STREAM-like bandwidth roofline for llm.rattle (kanban s118).
 *
 * Measures copy/scale/add/triad bandwidth (GB/s = 1e9 B/s, STREAM-counted
 * bytes: copy/scale 16 B/elem, add/triad 24 B/elem; write-allocate traffic
 * is extra and not counted) at per-array sizes spanning L1/L2/L3/DRAM.
 * Each thread owns its own three arrays of the stated size, so per-core
 * cache residency is the same at t1 and t2 and the reported bandwidth is
 * the aggregate. Threads pin themselves to successive CPUs from the
 * affinity mask the caller set (run.sh uses taskset), so t2 lands on the
 * two CPUs named there. Every sample is barrier-synchronised, timed per
 * thread, and charged at the slowest thread's elapsed time. The headline
 * number is the median of SAMPLES samples; min/max are printed too.
 *
 * Correctness: a=1, b=2, c=0 initially; one pass of copy,scale,add,triad
 * (scalar 3) leaves a=1, b=3, c=10 exactly, and copy resets c each pass,
 * so after any number of passes the sums must be n, 3n, 10n. Checked
 * after warmup and after timing; any mismatch exits nonzero. A compiler
 * barrier between passes stops repeated identical passes being collapsed.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SAMPLES 21
#define TARGET_BYTES (256.0 * 1024 * 1024) /* counted traffic per sample */
#define SCALAR 3.0

static const size_t sizes_kib[] = {8, 64, 512, 4096, 16384, 65536};
#define N_SIZES (sizeof sizes_kib / sizeof sizes_kib[0])
enum { COPY, SCALE, ADD, TRIAD, N_KERNELS };
static const char *kernel_names[N_KERNELS] = {"copy", "scale", "add", "triad"};
static const double bytes_per_elem[N_KERNELS] = {16, 16, 24, 24};

static int n_threads;
static int thread_cpu[64];
static pthread_barrier_t barrier;
/* elapsed[thread][size][kernel][sample] in seconds */
static double *elapsed;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void run_kernel(int kernel, double *restrict a, double *restrict b,
                       double *restrict c, size_t n, size_t iters) {
    for (size_t it = 0; it < iters; it++) {
        switch (kernel) {
        case COPY:
            for (size_t i = 0; i < n; i++) c[i] = a[i];
            break;
        case SCALE:
            for (size_t i = 0; i < n; i++) b[i] = SCALAR * c[i];
            break;
        case ADD:
            for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
            break;
        case TRIAD:
            for (size_t i = 0; i < n; i++) c[i] = a[i] + SCALAR * b[i];
            break;
        }
        __asm__ volatile("" ::: "memory");
    }
}

static int checksum_ok(const double *a, const double *b, const double *c,
                       size_t n) {
    double sa = 0, sb = 0, sc = 0;
    for (size_t i = 0; i < n; i++) { sa += a[i]; sb += b[i]; sc += c[i]; }
    return sa == (double)n && sb == 3.0 * (double)n && sc == 10.0 * (double)n;
}

static void *worker(void *arg) {
    long tid = (long)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(thread_cpu[tid], &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) != 0) {
        fprintf(stderr, "thread %ld: cannot pin to cpu%d\n", tid, thread_cpu[tid]);
        exit(1);
    }
    for (size_t s = 0; s < N_SIZES; s++) {
        size_t n = sizes_kib[s] * 1024 / sizeof(double);
        double *a = aligned_alloc(64, n * sizeof(double));
        double *b = aligned_alloc(64, n * sizeof(double));
        double *c = aligned_alloc(64, n * sizeof(double));
        if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); exit(1); }
        for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
        for (int k = 0; k < N_KERNELS; k++)
            run_kernel(k, a, b, c, n, 1); /* warmup + first touch */
        if (!checksum_ok(a, b, c, n)) {
            fprintf(stderr, "checksum FAIL after warmup, size %zu KiB\n", sizes_kib[s]);
            exit(1);
        }
        for (int k = 0; k < N_KERNELS; k++) {
            double counted = bytes_per_elem[k] * (double)n;
            size_t iters = (size_t)(TARGET_BYTES / counted + 0.5);
            if (iters < 1) iters = 1;
            for (int sample = 0; sample < SAMPLES; sample++) {
                pthread_barrier_wait(&barrier);
                double t0 = now_s();
                run_kernel(k, a, b, c, n, iters);
                elapsed[((tid * N_SIZES + s) * N_KERNELS + k) * SAMPLES + sample] =
                    now_s() - t0;
            }
        }
        if (!checksum_ok(a, b, c, n)) {
            fprintf(stderr, "checksum FAIL after timing, size %zu KiB\n", sizes_kib[s]);
            exit(1);
        }
        free(a); free(b); free(c);
        pthread_barrier_wait(&barrier); /* keep sizes in lockstep */
    }
    return NULL;
}

static int cmp_double(const void *x, const void *y) {
    double d = *(const double *)x - *(const double *)y;
    return (d > 0) - (d < 0);
}

static void print_machine(void) {
    char line[256];
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        while (fgets(line, sizeof line, f))
            if (strncmp(line, "model name", 10) == 0) {
                printf("cpu: %s", strchr(line, ':') + 2);
                break;
            }
        fclose(f);
    }
    printf("compiler: %s\n", __VERSION__);
    printf("threads: %d, pinned to cpu", n_threads);
    for (int t = 0; t < n_threads; t++) printf("%s%d", t ? "," : "", thread_cpu[t]);
    printf("\n");
    /* Cache topology of the first pinned CPU, from sysfs. */
    for (int idx = 0; idx < 8; idx++) {
        char path[128], level[16], type[32], size[32], shared[32];
        snprintf(path, sizeof path,
                 "/sys/devices/system/cpu/cpu%d/cache/index%d/level",
                 thread_cpu[0], idx);
        FILE *lf = fopen(path, "r");
        if (!lf) break;
        if (!fgets(level, sizeof level, lf)) { fclose(lf); break; }
        fclose(lf);
        const char *names[3] = {"type", "size", "shared_cpu_list"};
        char *dst[3] = {type, size, shared};
        for (int j = 0; j < 3; j++) {
            snprintf(path, sizeof path,
                     "/sys/devices/system/cpu/cpu%d/cache/index%d/%s",
                     thread_cpu[0], idx, names[j]);
            FILE *vf = fopen(path, "r");
            if (!vf || !fgets(dst[j], 32, vf)) strcpy(dst[j], "?\n");
            if (vf) fclose(vf);
        }
        level[strcspn(level, "\n")] = type[strcspn(type, "\n")] =
            size[strcspn(size, "\n")] = shared[strcspn(shared, "\n")] = '\0';
        printf("cache cpu%d: L%s %s %s shared by cpus %s\n",
               thread_cpu[0], level, type, size, shared);
    }
}

int main(int argc, char **argv) {
    n_threads = argc > 1 ? atoi(argv[1]) : 1;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return 1;
    int found = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && found < n_threads; cpu++)
        if (CPU_ISSET(cpu, &allowed)) thread_cpu[found++] = cpu;
    if (found < n_threads || n_threads < 1 || n_threads > 64) {
        fprintf(stderr, "need %d CPUs in affinity mask, have %d\n", n_threads, found);
        return 1;
    }
    elapsed = calloc((size_t)n_threads * N_SIZES * N_KERNELS * SAMPLES,
                     sizeof(double));
    if (!elapsed) return 1;
    print_machine();
    printf("samples per point: %d (median reported), target counted traffic "
           "per sample: %.0f MiB/thread\n", SAMPLES, TARGET_BYTES / 1048576);
    printf("%-10s %-8s %10s %10s %10s\n", "array_KiB", "kernel",
           "median_GBps", "min_GBps", "max_GBps");
    fflush(stdout);

    pthread_barrier_init(&barrier, NULL, (unsigned)n_threads);
    pthread_t threads[64];
    for (long t = 0; t < n_threads; t++)
        if (pthread_create(&threads[t], NULL, worker, (void *)t) != 0) return 1;
    for (int t = 0; t < n_threads; t++) pthread_join(threads[t], NULL);

    for (size_t s = 0; s < N_SIZES; s++) {
        size_t n = sizes_kib[s] * 1024 / sizeof(double);
        for (int k = 0; k < N_KERNELS; k++) {
            double counted = bytes_per_elem[k] * (double)n;
            size_t iters = (size_t)(TARGET_BYTES / counted + 0.5);
            if (iters < 1) iters = 1;
            double gbps[SAMPLES];
            for (int sample = 0; sample < SAMPLES; sample++) {
                double slowest = 0;
                for (int t = 0; t < n_threads; t++) {
                    double e = elapsed[((t * N_SIZES + s) * N_KERNELS + k) *
                                       SAMPLES + sample];
                    if (e > slowest) slowest = e;
                }
                gbps[sample] = counted * (double)iters * n_threads / slowest / 1e9;
            }
            qsort(gbps, SAMPLES, sizeof(double), cmp_double);
            printf("%-10zu %-8s %10.2f %10.2f %10.2f\n", sizes_kib[s],
                   kernel_names[k], gbps[SAMPLES / 2], gbps[0], gbps[SAMPLES - 1]);
        }
    }
    printf("checksum: PASS (all sizes, warmup and post-timing)\n");
    return 0;
}
