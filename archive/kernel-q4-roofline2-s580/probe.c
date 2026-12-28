// s580 Q4_K roofline stage2 probe (from s479). AVX2 intrinsics replica of
// shipped matvec_nib64_q4/q4_sm_nib64 (r64-nib-x16-u4) + stage-
// stripped variants on identical u footprint. Synthetic data only.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define B 4 // blocks per row (cols 1024)

typedef struct {
    int G;
    uint8_t *u;      // G*B*8192
    uint8_t *scales; // G*B*8*64
    uint8_t *mins;   // G*B*8*64
    float *d;        // G*B*64
    float *dmin;     // G*B*64
    int8_t qs[B][256];
    int16_t bsums[B][16];
    float act_d[B];
} Data;

static uint64_t rng_state;
static uint32_t rnd(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

static void gen(Data *dt, int G) {
    dt->G = G;
    dt->u = aligned_alloc(64, (size_t)G * B * 8192);
    dt->scales = aligned_alloc(64, (size_t)G * B * 512);
    dt->mins = aligned_alloc(64, (size_t)G * B * 512);
    dt->d = aligned_alloc(64, (size_t)G * B * 256);
    dt->dmin = aligned_alloc(64, (size_t)G * B * 256);
    if (!dt->u || !dt->scales || !dt->mins || !dt->d || !dt->dmin) exit(2);
    rng_state = 0x479479479ULL;
    for (size_t i = 0; i < (size_t)G * B * 8192; i++) dt->u[i] = rnd() & 0xff;
    for (size_t i = 0; i < (size_t)G * B * 512; i++) {
        dt->scales[i] = rnd() & 63;
        dt->mins[i] = rnd() & 63;
    }
    for (size_t i = 0; i < (size_t)G * B * 64; i++) {
        dt->d[i] = 0.001f * (1 + (rnd() & 15));
        dt->dmin[i] = 0.001f * (1 + (rnd() & 15));
    }
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < 256; i++) dt->qs[b][i] = (int)(rnd() % 255) - 127;
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += dt->qs[b][16 * j + k];
            dt->bsums[b][j] = (int16_t)s;
        }
        dt->act_d[b] = 0.01f * (b + 1);
    }
}
static void freedt(Data *dt) {
    free(dt->u); free(dt->scales); free(dt->mins); free(dt->d); free(dt->dmin);
}

// full shipped-form replica; out may be NULL (checksum only)
#define FULL_K(ACC_E0,ACC_E1,ACC_O0,ACC_O1,K) do { \
    __m256i v8 = _mm256_loadu_si256((const __m256i *)(u_base + (j * 32 + (K)) * 32)); \
    __m256i v0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v8)); \
    __m256i v1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v8, 1)); \
    __m256i q = _mm256_set1_epi16(dt->qs[b][j * 32 + (K)]); \
    ACC_E0 = _mm256_add_epi16(ACC_E0, _mm256_mullo_epi16(_mm256_and_si256(v0, mask), q)); \
    ACC_E1 = _mm256_add_epi16(ACC_E1, _mm256_mullo_epi16(_mm256_and_si256(v1, mask), q)); \
    ACC_O0 = _mm256_add_epi16(ACC_O0, _mm256_mullo_epi16(_mm256_srli_epi16(v0, 4), q)); \
    ACC_O1 = _mm256_add_epi16(ACC_O1, _mm256_mullo_epi16(_mm256_srli_epi16(v1, 4), q)); \
    } while (0)
// s += widen(acc_a+acc_b) * meta32 ; m += meta32 * bs
// MODE: 0 full, 1 nomin, 2 noscale, 3 nometa, 4 madd (timing-only)
#define EPI(S0,S1,S2,S3,M0,M1,M2,M3,AA0,AA1,AB0,AB1,SCALES,MINS,BS,MODE) do { \
    __m256i a0_ = _mm256_add_epi16(AA0, AB0); \
    __m256i a1_ = _mm256_add_epi16(AA1, AB1); \
    __m256i sc0_ = (MODE)==3 ? _mm256_set1_epi16(1) : _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(SCALES))); \
    __m256i sc1_ = (MODE)==3 ? _mm256_set1_epi16(1) : _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)((SCALES) + 16))); \
    __m256i mn0_ = (MODE)==3 ? _mm256_set1_epi16(1) : _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(MINS))); \
    __m256i mn1_ = (MODE)==3 ? _mm256_set1_epi16(1) : _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)((MINS) + 16))); \
    if ((MODE)==4) { \
        __m256i bs16_ = _mm256_set1_epi16((short)(BS)); \
        S0 = _mm256_add_epi32(S0, _mm256_madd_epi16(a0_, sc0_)); \
        S2 = _mm256_add_epi32(S2, _mm256_madd_epi16(a1_, sc1_)); \
        M0 = _mm256_add_epi32(M0, _mm256_madd_epi16(mn0_, bs16_)); \
        M2 = _mm256_add_epi32(M2, _mm256_madd_epi16(mn1_, bs16_)); \
    } else { \
        __m256i bs_ = _mm256_set1_epi32(BS); \
        if ((MODE)!=2) { \
        S0 = _mm256_add_epi32(S0, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0_)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sc0_)))); \
        S1 = _mm256_add_epi32(S1, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0_,1)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sc0_,1)))); \
        S2 = _mm256_add_epi32(S2, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1_)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sc1_)))); \
        S3 = _mm256_add_epi32(S3, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1_,1)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sc1_,1)))); \
        } \
        if ((MODE)==2) S0 = _mm256_add_epi32(S0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0_))); \
        if ((MODE)!=1) { \
        M0 = _mm256_add_epi32(M0, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(mn0_)), bs_)); \
        M1 = _mm256_add_epi32(M1, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(mn0_,1)), bs_)); \
        M2 = _mm256_add_epi32(M2, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(mn1_)), bs_)); \
        M3 = _mm256_add_epi32(M3, _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(mn1_,1)), bs_)); \
        } \
    } } while (0)
#define OUTACC(OUT,S,M,DOFF) do { \
    OUT = _mm256_add_ps(OUT, _mm256_mul_ps(ad, _mm256_sub_ps( \
        _mm256_mul_ps(_mm256_loadu_ps(dt->d + (DOFF)), _mm256_cvtepi32_ps(S)), \
        _mm256_mul_ps(_mm256_loadu_ps(dt->dmin + (DOFF)), _mm256_cvtepi32_ps(M))))); \
    } while (0)
static __attribute__((always_inline)) inline int64_t full_impl(const Data *dt, float *out, const int MODE) {
    int64_t chk = 0;
    const __m256i mask = _mm256_set1_epi16(0x0f);
    for (int rg = 0; rg < dt->G; rg++) {
        __m256 oe0=_mm256_setzero_ps(),oe1=_mm256_setzero_ps(),oe2=_mm256_setzero_ps(),oe3=_mm256_setzero_ps();
        __m256 oo0=_mm256_setzero_ps(),oo1=_mm256_setzero_ps(),oo2=_mm256_setzero_ps(),oo3=_mm256_setzero_ps();
        for (int b = 0; b < B; b++) {
            __m256i se0=_mm256_setzero_si256(),se1=_mm256_setzero_si256(),se2=_mm256_setzero_si256(),se3=_mm256_setzero_si256();
            __m256i me0=_mm256_setzero_si256(),me1=_mm256_setzero_si256(),me2=_mm256_setzero_si256(),me3=_mm256_setzero_si256();
            __m256i so0=_mm256_setzero_si256(),so1=_mm256_setzero_si256(),so2=_mm256_setzero_si256(),so3=_mm256_setzero_si256();
            __m256i mo0=_mm256_setzero_si256(),mo1=_mm256_setzero_si256(),mo2=_mm256_setzero_si256(),mo3=_mm256_setzero_si256();
            const uint8_t *u_base = dt->u + ((size_t)rg * B + b) * 8192;
            size_t meta_base = ((size_t)rg * B + b) * 512;
            for (int j = 0; j < 8; j++) {
                __m256i ae0=_mm256_setzero_si256(), ae1=_mm256_setzero_si256();
                __m256i be0=_mm256_setzero_si256(), be1=_mm256_setzero_si256();
                __m256i ao0=_mm256_setzero_si256(), ao1=_mm256_setzero_si256();
                __m256i bo0=_mm256_setzero_si256(), bo1=_mm256_setzero_si256();
                for (int k = 0; k < 16; k++) FULL_K(ae0,ae1,ao0,ao1,k);
                for (int k = 16; k < 32; k++) FULL_K(be0,be1,bo0,bo1,k);
                size_t moff = meta_base + j * 64;
                int bs = dt->bsums[b][2 * j] + dt->bsums[b][2 * j + 1];
                EPI(se0,se1,se2,se3,me0,me1,me2,me3,ae0,ae1,be0,be1,
                    dt->scales + moff, dt->mins + moff, bs, MODE);
                EPI(so0,so1,so2,so3,mo0,mo1,mo2,mo3,ao0,ao1,bo0,bo1,
                    dt->scales + moff + 32, dt->mins + moff + 32, bs, MODE);
            }
            size_t doff = ((size_t)rg * B + b) * 64;
            __m256 ad = _mm256_set1_ps(dt->act_d[b]);
            OUTACC(oe0,se0,me0,doff);    OUTACC(oe1,se1,me1,doff+8);
            OUTACC(oe2,se2,me2,doff+16); OUTACC(oe3,se3,me3,doff+24);
            OUTACC(oo0,so0,mo0,doff+32); OUTACC(oo1,so1,mo1,doff+40);
            OUTACC(oo2,so2,mo2,doff+48); OUTACC(oo3,so3,mo3,doff+56);
        }
        float te[32], to[32];
        _mm256_storeu_ps(te,oe0); _mm256_storeu_ps(te+8,oe1);
        _mm256_storeu_ps(te+16,oe2); _mm256_storeu_ps(te+24,oe3);
        _mm256_storeu_ps(to,oo0); _mm256_storeu_ps(to+8,oo1);
        _mm256_storeu_ps(to+16,oo2); _mm256_storeu_ps(to+24,oo3);
        for (int p = 0; p < 32; p++) {
            if (out) { out[rg * 64 + 2 * p] = te[p]; out[rg * 64 + 2 * p + 1] = to[p]; }
            uint32_t be_, bo_;
            memcpy(&be_, &te[p], 4); memcpy(&bo_, &to[p], 4);
            chk += (int32_t)be_ + (int32_t)bo_;
        }
    }
    return chk;
}

static int64_t run_full(const Data *dt, float *o) { return full_impl(dt, o, 0); }
static int64_t run_nomin(const Data *dt, float *o) { return full_impl(dt, o, 1); }
static int64_t run_noscale(const Data *dt, float *o) { return full_impl(dt, o, 2); }
static int64_t run_nometa(const Data *dt, float *o) { return full_impl(dt, o, 3); }
static int64_t run_madd(const Data *dt, float *o) { return full_impl(dt, o, 4); }
static int64_t run_load(const Data *dt, float *out) {
    (void)out;
    size_t n = (size_t)dt->G * B * 8192 / 32;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(),
            a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    const __m256i *p = (const __m256i *)dt->u;
    for (size_t i = 0; i + 4 <= n; i += 4) {
        a0 = _mm256_add_epi8(a0, _mm256_loadu_si256(p + i));
        a1 = _mm256_add_epi8(a1, _mm256_loadu_si256(p + i + 1));
        a2 = _mm256_add_epi8(a2, _mm256_loadu_si256(p + i + 2));
        a3 = _mm256_add_epi8(a3, _mm256_loadu_si256(p + i + 3));
    }
    __m256i a = _mm256_add_epi8(_mm256_add_epi8(a0, a1), _mm256_add_epi8(a2, a3));
    uint8_t tmp[32]; _mm256_storeu_si256((__m256i *)tmp, a);
    int64_t chk = 0;
    for (int i = 0; i < 32; i++) chk += tmp[i];
    return chk;
}

// mode: 0 extract-only, 1 noextract (mul unextracted), 2 noepi
#define STAGE_K(ACC_E0,ACC_E1,ACC_O0,ACC_O1,K) do { \
    __m256i v8 = _mm256_loadu_si256((const __m256i *)(u_base + (j * 32 + (K)) * 32)); \
    __m256i v0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v8)); \
    __m256i v1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v8, 1)); \
    if (mode == 0) { \
        ACC_E0 = _mm256_add_epi16(ACC_E0, _mm256_and_si256(v0, mask)); \
        ACC_E1 = _mm256_add_epi16(ACC_E1, _mm256_and_si256(v1, mask)); \
        ACC_O0 = _mm256_add_epi16(ACC_O0, _mm256_srli_epi16(v0, 4)); \
        ACC_O1 = _mm256_add_epi16(ACC_O1, _mm256_srli_epi16(v1, 4)); \
    } else { \
        __m256i q = _mm256_set1_epi16(dt->qs[b][j * 32 + (K)]); \
        __m256i e0 = mode == 1 ? v0 : _mm256_and_si256(v0, mask); \
        __m256i e1 = mode == 1 ? v1 : _mm256_and_si256(v1, mask); \
        __m256i o0 = mode == 1 ? v0 : _mm256_srli_epi16(v0, 4); \
        __m256i o1 = mode == 1 ? v1 : _mm256_srli_epi16(v1, 4); \
        ACC_E0 = _mm256_add_epi16(ACC_E0, _mm256_mullo_epi16(e0, q)); \
        ACC_E1 = _mm256_add_epi16(ACC_E1, _mm256_mullo_epi16(e1, q)); \
        ACC_O0 = _mm256_add_epi16(ACC_O0, _mm256_mullo_epi16(o0, q)); \
        ACC_O1 = _mm256_add_epi16(ACC_O1, _mm256_mullo_epi16(o1, q)); \
    } } while (0)
static int64_t run_stage(const Data *dt, float *out, int mode) {
    (void)out;
    const __m256i mask = _mm256_set1_epi16(0x0f);
    int64_t chk = 0;
    for (int rg = 0; rg < dt->G; rg++) {
        __m256i ae0=_mm256_setzero_si256(), ae1=_mm256_setzero_si256();
        __m256i be0=_mm256_setzero_si256(), be1=_mm256_setzero_si256();
        __m256i ao0=_mm256_setzero_si256(), ao1=_mm256_setzero_si256();
        __m256i bo0=_mm256_setzero_si256(), bo1=_mm256_setzero_si256();
        for (int b = 0; b < B; b++) {
            const uint8_t *u_base = dt->u + ((size_t)rg * B + b) * 8192;
            for (int j = 0; j < 8; j++) {
                if (mode != 2) {
                    ae0=ae1=be0=be1=ao0=ao1=bo0=bo1=_mm256_setzero_si256();
                }
                for (int k = 0; k < 16; k++) STAGE_K(ae0,ae1,ao0,ao1,k);
                for (int k = 16; k < 32; k++) STAGE_K(be0,be1,bo0,bo1,k);
                if (mode != 2)
                    chk += _mm256_extract_epi16(ae0, 0)
                         + _mm256_extract_epi16(bo1, 15);
            }
        }
        int16_t tmp[16];
        _mm256_storeu_si256((__m256i *)tmp, _mm256_add_epi16(ae0, be0));
        for (int i = 0; i < 16; i++) chk += tmp[i];
        _mm256_storeu_si256((__m256i *)tmp, _mm256_add_epi16(ao1, bo1));
        for (int i = 0; i < 16; i++) chk += tmp[i];
    }
    return chk;
}
static int64_t run_noepi(const Data *dt, float *o) { return run_stage(dt, o, 2); }

static void oracle(const Data *dt, float *out) {
    for (int rg = 0; rg < dt->G; rg++)
        for (int r = 0; r < 64; r++) {
            int p = r / 2, parity = r % 2;
            float acc = 0.0f;
            for (int b = 0; b < B; b++) {
                int32_t S = 0, M = 0;
                for (int j = 0; j < 8; j++) {
                    int32_t D = 0;
                    for (int k = 0; k < 32; k++) {
                        uint8_t byte = dt->u[(((size_t)rg * B + b) * 256 + j * 32 + k) * 32 + p];
                        int nib = parity ? byte >> 4 : byte & 0x0f;
                        D += nib * dt->qs[b][j * 32 + k];
                    }
                    size_t moff = ((size_t)rg * B + b) * 512 + j * 64 + parity * 32 + p;
                    S += dt->scales[moff] * D;
                    M += dt->mins[moff] * (dt->bsums[b][2 * j] + dt->bsums[b][2 * j + 1]);
                }
                size_t doff = ((size_t)rg * B + b) * 64 + parity * 32 + p;
                acc += dt->act_d[b] * (dt->d[doff] * (float)S - dt->dmin[doff] * (float)M);
            }
            out[rg * 64 + r] = acc;
        }
}

typedef int64_t (*Fn)(const Data *, float *);
static const struct { const char *name; Fn fn; } VAR[] = {
    {"full", run_full}, {"full2", run_full}, {"load", run_load},
    {"noepi", run_noepi}, {"epi-nomin", run_nomin},
    {"epi-noscale", run_noscale}, {"epi-nometa", run_nometa},
    {"epi-madd", run_madd},
};
#define NVAR 8

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int main(void) {
    // exactness gate
    Data small; gen(&small, 3);
    float *got = malloc(3 * 64 * 4), *want = malloc(3 * 64 * 4);
    run_full(&small, got);
    oracle(&small, want);
    int bad = memcmp(got, want, 3 * 64 * 4) != 0;
    printf("EXACT %s (192 f32 outputs bit-identical vs scalar oracle)\n",
           bad ? "FAIL" : "PASS");
    if (bad) return 1;
    free(got); free(want); freedt(&small);

    const struct { const char *label; int G; int reps; } SIZES[] = {
        {"256KiB", 8, 100}, {"4MiB", 128, 8}, {"64MiB", 2048, 1},
    };
    Data dts[3];
    for (int s = 0; s < 3; s++) {
        gen(&dts[s], SIZES[s].G);
        for (int v = 0; v < NVAR; v++) VAR[v].fn(&dts[s], NULL); // warmup
    }
    printf("size,variant,round,ns,checksum\n");
    for (int round = 0; round < 25; round++) {
        for (int t = 0; t < 3 * NVAR; t++) {
            int c = (t + round * 7) % (3 * NVAR); // rotating combo order
            int s = c / NVAR, v = c % NVAR;
            int64_t t0 = now_ns();
            int64_t chk = 0;
            for (int r = 0; r < SIZES[s].reps; r++) chk += VAR[v].fn(&dts[s], NULL);
            int64_t ns = now_ns() - t0;
            printf("%s,%s,%d,%lld,%lld\n", SIZES[s].label, VAR[v].name,
                   round, (long long)ns, (long long)chk);
            fflush(stdout);
        }
    }
    for (int s = 0; s < 3; s++) freedt(&dts[s]);
    return 0;
}
