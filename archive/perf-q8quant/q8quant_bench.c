// s120: Q8_K activation quantizer microbench — scalar vs AVX2 vs
// AVX-VNNI-era SIMD, bit-identical to engine-v17 quantize_block
// (engine-v17/engine.rt, itself exact vs ggml quantize_row_q8_K_ref).
//
// Semantics reproduced exactly (finite inputs; engine activations):
//   signed max by amax, first wins ties; amax==0 -> d=0, qs=0, bsums=0;
//   iscale = -127.0f / max; qs[j] = min(127, nearest_int(iscale*x[j]))
//   with ggml magic-number round-to-nearest-even (no lower clamp in
//   engine; |v|<=127 by construction); bsums[b] = sum qs[16b..16b+16];
//   d = 1.0f / iscale.
// SIMD notes: _mm256_mul_ps/add_ps are IEEE-exact per lane, so the
// magic rounding is bit-identical; saturating packs are exact because
// values are in [-127,127] after the min(127) clamp. amax via fabs+max
// matches engine ax (x<0?-x:x) for finite x incl. -0 (zero block).
// First-wins signed max: vector amax, then scalar first-index scan.
//
// Rows = engine activation widths 1024 (H, 4 blocks) and 3072
// (I=ffn intermediate, 12 blocks). 32-row ring (hot, like engine),
// variants interleaved rotated rounds, median ns/row [VM t1].
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8K;
_Static_assert(sizeof(Q8K) == 292, "layout");

static int32_t nearest_int(float f) {
    float v = f + 12582912.0f;
    uint32_t b; memcpy(&b, &v, 4);
    return (int32_t)(b & 0x007fffff) - 0x00400000;
}

// Plain C translation, -O3 autovectorization allowed (like Rattle/LLVM
// on quantize_block); no intrinsics. This is the honest baseline.
static void quant_scalar(const float *x, Q8K *out, int blocks) {
    for (int blk = 0; blk < blocks; blk++, x += 256, out++) {
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float ax = x[j] < 0.0f ? -x[j] : x[j];
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0.0f) { memset(out, 0, sizeof *out); continue; }
        float iscale = -127.0f / max;
        for (int j = 0; j < 256; j++) {
            int32_t v = nearest_int(iscale * x[j]);
            out->qs[j] = (int8_t)(v > 127 ? 127 : v);
        }
        for (int b = 0; b < 16; b++) {
            int32_t s = 0;
            for (int i = 0; i < 16; i++) s += out->qs[b * 16 + i];
            out->bsums[b] = (int16_t)s;
        }
        out->d = 1.0f / iscale;
    }
}

// Shared AVX2 float core; bsums filled by caller variant.
__attribute__((target("avx2")))
static int quant_avx2_core(const float *x, Q8K *out, int blocks) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff);
    const __m256i bias = _mm256_set1_epi32(0x00400000);
    const __m256i clamp = _mm256_set1_epi32(127);
    int nonzero = 0;
    for (int blk = 0; blk < blocks; blk++, x += 256, out++) {
        __m256 vm = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(x + j), absmask);
            __m256 a1 = _mm256_and_ps(_mm256_loadu_ps(x + j + 8), absmask);
            __m256 a2 = _mm256_and_ps(_mm256_loadu_ps(x + j + 16), absmask);
            __m256 a3 = _mm256_and_ps(_mm256_loadu_ps(x + j + 24), absmask);
            vm = _mm256_max_ps(vm, _mm256_max_ps(_mm256_max_ps(a0, a1),
                                                 _mm256_max_ps(a2, a3)));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vm),
                                 _mm256_extractf128_ps(vm, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4e));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xb1));
        float amax = _mm_cvtss_f32(m128);
        if (amax == 0.0f) { memset(out, 0, sizeof *out); continue; }
        nonzero++;
        float max = 0.0f; // first index with |x|==amax (engine tie rule)
        for (int j = 0; j < 256; j++) {
            float ax = x[j] < 0.0f ? -x[j] : x[j];
            if (ax == amax) { max = x[j]; break; }
        }
        float iscale = -127.0f / max;
        __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < 256; j += 32) {
            __m256i v[4];
            for (int k = 0; k < 4; k++) {
                __m256 f = _mm256_add_ps(
                    _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * k)), magic);
                v[k] = _mm256_min_epi32(
                    _mm256_sub_epi32(_mm256_and_si256(
                        _mm256_castps_si256(f), mant), bias), clamp);
            }
            // 128-bit packs: exact element order by construction
            // (256-bit packs interleave lanes and need a fixup shuffle).
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(v[0]),
                                         _mm256_extracti128_si256(v[0], 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(v[1]),
                                         _mm256_extracti128_si256(v[1], 1));
            __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(v[2]),
                                         _mm256_extracti128_si256(v[2], 1));
            __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(v[3]),
                                         _mm256_extracti128_si256(v[3], 1));
            _mm_storeu_si128((__m128i *)(out->qs + j), _mm_packs_epi16(p0, p1));
            _mm_storeu_si128((__m128i *)(out->qs + j + 16), _mm_packs_epi16(p2, p3));
        }
        out->d = 1.0f / iscale;
    }
    return nonzero;
}

__attribute__((target("avx2")))
static void bsums_avx2(Q8K *out, int blocks) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int blk = 0; blk < blocks; blk++, out++) {
        for (int b = 0; b < 16; b++) {
            __m128i q = _mm_loadu_si128((const __m128i *)(out->qs + b * 16));
            __m256i w = _mm256_cvtepi8_epi16(q);          // 16 x i16
            __m256i pairs = _mm256_madd_epi16(w, ones);   // 8 x i32
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(pairs),
                                      _mm256_extracti128_si256(pairs, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            out->bsums[b] = (int16_t)_mm_cvtsi128_si32(s);
        }
    }
}

__attribute__((target("avx2,avxvnni")))
static void bsums_vnni(Q8K *out, int blocks) {
    // vpdpbusd is u8 x i8: bias qs by +128, dot with ones, subtract
    // 128*16 per 16-group. One 32B load = 2 groups; dpbusd gives
    // 8 x i32 partials (4 bytes each), hadd within each group half.
    const __m256i bias = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi8(1);
    for (int blk = 0; blk < blocks; blk++, out++) {
        for (int b = 0; b < 16; b += 2) {
            __m256i q = _mm256_loadu_si256(
                (const __m256i *)(out->qs + b * 16));
            __m256i acc = _mm256_dpbusd_epi32(
                _mm256_setzero_si256(), _mm256_xor_si256(q, bias), ones);
            __m128i lo = _mm256_castsi256_si128(acc);
            __m128i hi = _mm256_extracti128_si256(acc, 1);
            lo = _mm_hadd_epi32(lo, lo); lo = _mm_hadd_epi32(lo, lo);
            hi = _mm_hadd_epi32(hi, hi); hi = _mm_hadd_epi32(hi, hi);
            out->bsums[b]     = (int16_t)(_mm_cvtsi128_si32(lo) - 2048);
            out->bsums[b + 1] = (int16_t)(_mm_cvtsi128_si32(hi) - 2048);
        }
    }
}

__attribute__((target("avx2")))
static void quant_avx2(const float *x, Q8K *out, int blocks) {
    quant_avx2_core(x, out, blocks);
    bsums_avx2(out, blocks); // zero blocks: qs=0 -> bsums 0, exact
}
__attribute__((target("avx2,avxvnni")))
static void quant_vnni(const float *x, Q8K *out, int blocks) {
    quant_avx2_core(x, out, blocks);
    bsums_vnni(out, blocks);
}

typedef void (*QuantFn)(const float *, Q8K *, int);
static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rng(void) { // xorshift64*
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27; return rng_state * 0x2545f4914f6cdd1dULL;
}
static float frand(void) { // approx normal-ish in [-3,3]
    double s = 0;
    for (int i = 0; i < 4; i++) s += (rng() >> 11) * (1.0 / 9007199254740992.0);
    return (float)((s - 2.0) * 1.5);
}
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    struct { const char *name; QuantFn fn; } vars[] = {
        {"scalar", quant_scalar}, {"avx2", quant_avx2}, {"avx-vnni", quant_vnni},
    };
    const int NV = 3, RING = 32, ROUNDS = 31;
    int widths[] = {1024, 3072};
    // Correctness: random rows + edge blocks, full memcmp vs scalar.
    {
        int blocks = 12;
        float *x = malloc(3072 * 4);
        Q8K *ref = malloc(blocks * sizeof(Q8K)), *got = malloc(blocks * sizeof(Q8K));
        for (int trial = 0; trial < 200; trial++) {
            for (int i = 0; i < 3072; i++) x[i] = frand() * (trial % 7 + 1);
            if (trial == 0) memset(x, 0, 3072 * 4);                    // zero
            if (trial == 1) { memset(x, 0, 3072 * 4); x[5] = -2.5f; }  // neg spike
            if (trial == 2) for (int i = 0; i < 3072; i++) x[i] = (i % 2) ? 1.0f : -1.0f; // ties: first=-1
            if (trial == 3) for (int i = 0; i < 3072; i++) x[i] = 1e-30f * (i % 5 - 2);   // tiny
            if (trial == 4) for (int i = 0; i < 3072; i++) x[i] = 1e30f * (i % 3 - 1);    // huge
            if (trial == 5) for (int i = 0; i < 3072; i++) x[i] = -0.0f;                  // -0
            quant_scalar(x, ref, blocks);
            for (int v = 1; v < NV; v++) {
                memset(got, 0xaa, blocks * sizeof(Q8K));
                vars[v].fn(x, got, blocks);
                if (memcmp(ref, got, blocks * sizeof(Q8K))) {
                    printf("MISMATCH %s trial %d\n", vars[v].name, trial);
                    return 1;
                }
            }
        }
        printf("correctness: 200 trials x 12 blocks, avx2+avx-vnni memcmp-identical to scalar (d bits, qs, bsums)\n");
        free(x); free(ref); free(got);
    }
    for (int wi = 0; wi < 2; wi++) {
        int cols = widths[wi], blocks = cols / 256;
        float *rows = malloc((size_t)RING * cols * 4);
        for (int i = 0; i < RING * cols; i++) rows[i] = frand();
        Q8K *out = malloc(blocks * sizeof(Q8K));
        int reps = cols == 1024 ? 8000 : 3000; // per round, ring-cycled
        double times[3][31], raw[3][31]; volatile int64_t sink = 0;
        for (int r = 0; r < ROUNDS; r++) {
            for (int k = 0; k < NV; k++) {
                int v = (k + r) % NV; // rotate order
                double t0 = now_ns();
                for (int i = 0; i < reps; i++) {
                    vars[v].fn(rows + (size_t)(i % RING) * cols, out, blocks);
                    sink += out[0].qs[i & 255] + out[blocks - 1].bsums[0];
                }
                times[v][r] = raw[v][r] = (now_ns() - t0) / reps; // ns/row
            }
        }
        printf("cols=%d blocks=%d reps/round=%d rounds=%d [VM t1]\n",
               cols, blocks, reps, ROUNDS);
        double base = 0;
        for (int v = 0; v < NV; v++) {
            qsort(times[v], ROUNDS, 8, cmp_d);
            double med = times[v][ROUNDS / 2];
            if (v == 0) base = med;
            printf("  %-9s median %8.1f ns/row  %6.2f Gelem/s  %.2fx scalar  (min %.1f max %.1f)\n",
                   vars[v].name, med, cols / med, base / med,
                   times[v][0], times[v][ROUNDS - 1]);
            (void)base;
        }
        for (int v = 1; v < NV; v++) {
            double ratio[31];
            for (int r = 0; r < ROUNDS; r++) ratio[r] = raw[0][r] / raw[v][r];
            qsort(ratio, ROUNDS, 8, cmp_d);
            printf("  paired median speedup %-9s %.2fx scalar (IQR %.2f-%.2f)\n",
                   vars[v].name, ratio[ROUNDS / 2],
                   ratio[ROUNDS / 4], ratio[3 * ROUNDS / 4]);
        }
        printf("  sink=%lld\n", (long long)sink);
        free(rows); free(out);
    }
    return 0;
}
