// s230: measured-dispatch integration candidate (perf-dispatch/DESIGN.md
// + perf-autotune s199 policy, as a library engine startup can call).
//
// One contract, many bodies: dot_rows(u,q,rows) sums rows of 1024
// u in 0..15 times q in -127..127, exact integer on every path, so
// selection can cost speed, never correctness. Policy order:
// (1) RATTLE_DISPATCH override, (2) startup autotune microbench
// (checksum-gated, trust-gated, hard budget), (3) static table.
// Never widest-first: on this VM 512-bit streaming loses ~2x [VM t1]
// (s133), so decode defaults to AVX-VNNI-256 where present.
//
// Engine wiring today is blocked upstream (Rattle has no CPUID
// surface and asm bodies do not execute in the unproved engine,
// s121/s122: vpmaddubsw count 0); this is the plug-in-ready policy +
// bodies for the foreign-C route or an upstream dispatch surface.
#ifndef RATTLE_DISPATCH_H
#define RATTLE_DISPATCH_H

#include <stdint.h>

#define DISPATCH_COLS 1024

enum dispatch_path {
    DP_SCALAR,
    DP_AVX2,
    DP_VNNI256,
    DP_VNNI512,
    DP_N
};

typedef int64_t (*dispatch_dot_fn)(const uint8_t *u, const int8_t *q,
                                   long rows);

struct dispatch_features {
    int avx2, avxvnni, avx512vnni; // CPUID + OS state, see below
};

// Raw CPUID/XCR0 snapshot. Kept separate from decoding so the ladder
// is unit-testable on synthetic machines (Zen+ avx2-only, Alder-Lake
// avxvnni-without-512, hypervisor masking zmm state, ...).
struct dispatch_cpuid {
    uint32_t max_leaf;
    uint32_t leaf1_ecx;   // bit 27 OSXSAVE, bit 28 AVX
    uint32_t leaf7_0_ebx; // bit 5 AVX2, 16 AVX512F, 30 BW, 31 VL
    uint32_t leaf7_0_ecx; // bit 11 AVX512-VNNI
    uint32_t leaf7_1_eax; // bit 4 AVX-VNNI
    uint64_t xcr0;        // valid only if OSXSAVE; 0 otherwise
};

// Pure decode: CPUID bits alone SIGILL if the OS does not save the
// vector state, so XCR0 is load-bearing (DESIGN.md).
struct dispatch_features dispatch_decode_cpuid(struct dispatch_cpuid c);
struct dispatch_cpuid dispatch_read_cpuid(void); // host snapshot

struct dispatch_choice {
    enum dispatch_path decode, prefill;
    dispatch_dot_fn decode_fn, prefill_fn; // branch once per tensor
    const char *source; // "override" | "autotune" | "static"
    double overhead_ms; // autotune wall time, 0 if not run
    double gelem[2][DP_N]; // [regime][path] probe rates, 0 = unmeasured
    int checksum_ok;
};

const char *dispatch_path_name(enum dispatch_path p);
int dispatch_supported(enum dispatch_path p, struct dispatch_features f);
dispatch_dot_fn dispatch_kernel(enum dispatch_path p); // NULL if !supported
enum dispatch_path dispatch_static_pick(struct dispatch_features f);

// Pure pick from probe rates: trust gate (>2.5x spread = contamination,
// take static) + hysteresis (wider must beat incumbent by margin).
// Returns pick; *trusted set 0 when the trust gate fired.
enum dispatch_path dispatch_pick_from_rates(const double rates[DP_N],
                                            struct dispatch_features f,
                                            double margin,
                                            enum dispatch_path static_pick,
                                            int *trusted);

// Engine-startup entry: detect, apply policy, fill choice. Env:
// RATTLE_DISPATCH=scalar|avx2|avx-vnni-256|avx512-vnni-512|static|auto
// RATTLE_AUTOTUNE_BUDGET_MS (default 60). Never fails: any autotune
// error (OOM, checksum) falls back to the static pick.
void dispatch_init(struct dispatch_choice *c);

#endif
