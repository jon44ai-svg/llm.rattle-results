// s157: madvise sequential/willneed on the weight arena.
//
// Engine-v17 reality (engine-v17/engine.rt, default --prefill repack):
// NO file mmap and NO resident original arena. Load streams tensors
// with read_exact_at (pread) in row-groups, repacking into anonymous
// Vec allocations (repacked_bytes=457668608 for Qwen3-0.6B Q4_K_M).
// Decode then streams that ~458 MB anonymous repacked store once per
// token. --prefill orig-drop instead preads the whole data section
// (390753280 B) into a page-aligned Vec<u8, Mapped> anonymous arena,
// keeps it through first prefill, drops it before decode.
//
// So madvise has three candidate surfaces, all benched here:
//  A. anon arena (the repacked decode store), warm, advice toggled
//     per round on the same VMA: NORMAL/SEQUENTIAL/WILLNEED/RANDOM,
//     plus HUGEPAGE applied before first touch on a fresh arena
//     (THP is in madvise mode on this VM).
//  B. file mmap of the GGUF, warm page cache, advice toggled per
//     round (the orig-drop / hypothetical mmap-load surface).
//  C. cold load (page cache evicted via posix_fadvise DONTNEED
//     before every sample; host/overlay cache may still serve):
//     pread into anon (current engine) with fadvise none/SEQUENTIAL/
//     WILLNEED, mmap+touch with madvise NORMAL/SEQUENTIAL/WILLNEED,
//     mmap MAP_POPULATE. Load+first-stream timed together.
//
// Access pattern: sequential u64 stream over the whole arena with
// 4 accumulators (decode reads every weight byte once per token, in
// tensor order; pure stream is the bandwidth ceiling, engine decode
// is compute-bound well below it). Checksum must match across all
// variants of a phase. Rounds are interleaved with rotated order;
// headline = median of same-round paired ratios vs the phase base,
// absolutes are contention-depressed (parallel benches on this VM).
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *what) { perror(what); exit(1); }

static uint64_t stream_sum(const uint8_t *p, size_t n) {
    const uint64_t *w = (const uint64_t *)p;
    if (n > (size_t)1 << 40) return 0; // bound for the optimizer
    size_t m = n / 8;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = 0;
    for (; i + 4 <= m; i += 4) {
        a0 += w[i]; a1 += w[i + 1]; a2 += w[i + 2]; a3 += w[i + 3];
    }
    for (size_t j = 0; j < m % 4; j++) a0 += w[i + j];
    return a0 + a1 + a2 + a3;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// times[variant][round]; report median ms, GB/s, paired ratio vs base
static void report(const char *phase, const char *names[], int nv,
                   int rounds, double *times, size_t bytes, int base) {
    printf("== %s (%zu B, %d rounds, paired vs %s) ==\n",
           phase, bytes, rounds, names[base]);
    for (int v = 0; v < nv; v++) {
        double med = median(&times[v * rounds], rounds);
        double ratios[64];
        for (int r = 0; r < rounds; r++)
            ratios[r] = times[base * rounds + r] / times[v * rounds + r];
        double pr = median(ratios, rounds);
        printf("%-28s median %8.2f ms  %6.2f GB/s  paired x%.3f\n",
               names[v], med * 1e3, bytes / med / 1e9, pr);
    }
}

static void check_sum(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        printf("CHECKSUM FAIL %s got=%016" PRIx64 " want=%016" PRIx64 "\n",
               what, got, want);
        exit(1);
    }
}

#define ANON_BYTES 457668608ull /* engine-v17 repacked_bytes */
#define ROUNDS_WARM 15
#define ROUNDS_COLD 5

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *path = argc > 1 ? argv[1]
        : "/home/hatch/workspace/models/Qwen3-0.6B-Q4_K_M.gguf";
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("open model");
    struct stat st;
    if (fstat(fd, &st) < 0) die("fstat");
    size_t fbytes = (size_t)st.st_size;
    printf("model %s %zu B\n", path, fbytes);

    // ---- Phase A: anonymous arena, warm ----
    {
        const char *names[] = {"anon NORMAL", "anon SEQUENTIAL",
                               "anon WILLNEED", "anon RANDOM"};
        int adv[] = {MADV_NORMAL, MADV_SEQUENTIAL, MADV_WILLNEED,
                     MADV_RANDOM};
        int nv = 4;
        uint8_t *p = mmap(NULL, ANON_BYTES, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) die("mmap anon");
        double t0 = now_s();
        for (size_t i = 0; i < ANON_BYTES; i += 4096) p[i] = (uint8_t)(i >> 12);
        // fill every byte deterministically (page-touch above only
        // faults; stream checksum needs stable contents)
        memset(p, 0x5a, ANON_BYTES);
        printf("anon fill %.2f ms\n", (now_s() - t0) * 1e3);
        uint64_t want = stream_sum(p, ANON_BYTES);
        double times[4 * ROUNDS_WARM];
        for (int r = 0; r < ROUNDS_WARM; r++) {
            for (int k = 0; k < nv; k++) {
                int v = (k + r) % nv;
                if (madvise(p, ANON_BYTES, adv[v]) < 0) die("madvise anon");
                double s = now_s();
                uint64_t sum = stream_sum(p, ANON_BYTES);
                times[v * ROUNDS_WARM + r] = now_s() - s;
                check_sum(names[v], sum, want);
            }
        }
        report("A anon warm stream [VM t1]", names, nv, ROUNDS_WARM,
               times, ANON_BYTES, 0);
        munmap(p, ANON_BYTES);
    }
    // ---- Phase A2: HUGEPAGE before first touch, fresh arena ----
    {
        uint8_t *p = mmap(NULL, ANON_BYTES, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) die("mmap anon hugepage");
        int rc = madvise(p, ANON_BYTES, MADV_HUGEPAGE);
        double t0 = now_s();
        memset(p, 0x5a, ANON_BYTES);
        double fill = now_s() - t0;
        uint64_t want = stream_sum(p, ANON_BYTES);
        double times[ROUNDS_WARM];
        for (int r = 0; r < ROUNDS_WARM; r++) {
            double s = now_s();
            check_sum("anon HUGEPAGE", stream_sum(p, ANON_BYTES), want);
            times[r] = now_s() - s;
        }
        const char *names[] = {"anon HUGEPAGE (pre-touch)"};
        report("A2 anon hugepage stream [VM t1]", names, 1, ROUNDS_WARM,
               times, ANON_BYTES, 0);
        printf("hugepage madvise rc=%d fill %.2f ms\n", rc, fill * 1e3);
        FILE *f = fopen("/proc/self/smaps_rollup", "r");
        if (f) {
            char line[256];
            while (fgets(line, sizeof line, f))
                if (strstr(line, "AnonHugePages") || strstr(line, "Rss:"))
                    printf("smaps_rollup %s", line);
            fclose(f);
        }
        munmap(p, ANON_BYTES);
    }
    // ---- Phase B: file mmap, warm page cache ----
    uint64_t file_want;
    {
        const char *names[] = {"file-mmap NORMAL", "file-mmap SEQUENTIAL",
                               "file-mmap WILLNEED", "file-mmap RANDOM"};
        int adv[] = {MADV_NORMAL, MADV_SEQUENTIAL, MADV_WILLNEED,
                     MADV_RANDOM};
        int nv = 4;
        uint8_t *p = mmap(NULL, fbytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) die("mmap file");
        file_want = stream_sum(p, fbytes); // warm
        double times[4 * ROUNDS_WARM];
        for (int r = 0; r < ROUNDS_WARM; r++) {
            for (int k = 0; k < nv; k++) {
                int v = (k + r) % nv;
                if (madvise(p, fbytes, adv[v]) < 0) die("madvise file");
                double s = now_s();
                uint64_t sum = stream_sum(p, fbytes);
                times[v * ROUNDS_WARM + r] = now_s() - s;
                check_sum(names[v], sum, file_want);
            }
        }
        report("B file-mmap warm stream [VM t1]", names, nv, ROUNDS_WARM,
               times, fbytes, 0);
        munmap(p, fbytes);
    }
    // ---- Phase C: cold load (evict page cache before each sample) ----
    {
        const char *names[] = {
            "cold pread (engine now)", "cold pread+fadvise SEQUENTIAL",
            "cold pread+fadvise WILLNEED", "cold mmap NORMAL+touch",
            "cold mmap SEQUENTIAL+touch", "cold mmap WILLNEED+touch",
            "cold mmap POPULATE+touch"};
        int nv = 7;
        uint8_t *buf = mmap(NULL, fbytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf == MAP_FAILED) die("mmap cold buf");
        memset(buf, 1, fbytes); // fault anon buf once, reuse
        double times[7 * ROUNDS_COLD];
        for (int r = 0; r < ROUNDS_COLD; r++) {
            for (int k = 0; k < nv; k++) {
                int v = (k + r) % nv;
                if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) < 0)
                    die("fadvise DONTNEED");
                double s = now_s();
                uint64_t sum;
                if (v < 3) {
                    if (v == 1) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                    if (v == 2) posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
                    size_t got = 0;
                    while (got < fbytes) {
                        ssize_t n = pread(fd, buf + got, fbytes - got, got);
                        if (n <= 0) die("pread");
                        got += (size_t)n;
                    }
                    sum = stream_sum(buf, fbytes);
                } else {
                    int flags = MAP_PRIVATE | (v == 6 ? MAP_POPULATE : 0);
                    uint8_t *p = mmap(NULL, fbytes, PROT_READ, flags, fd, 0);
                    if (p == MAP_FAILED) die("mmap cold");
                    if (v == 4) madvise(p, fbytes, MADV_SEQUENTIAL);
                    if (v == 5) madvise(p, fbytes, MADV_WILLNEED);
                    sum = stream_sum(p, fbytes);
                    munmap(p, fbytes);
                }
                times[v * ROUNDS_COLD + r] = now_s() - s;
                check_sum(names[v], sum, file_want);
            }
        }
        report("C cold load+stream [VM t1]", names, nv, ROUNDS_COLD,
               times, fbytes, 0);
        munmap(buf, fbytes);
    }
    printf("ALL CHECKSUMS MATCH file_sum=%016" PRIx64 "\n", file_want);
    close(fd);
    return 0;
}
