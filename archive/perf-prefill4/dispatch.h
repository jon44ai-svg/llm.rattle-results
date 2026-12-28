// Prefill/decode VNNI dispatch selector (s397). Pure logic, no CPUID:
// caller probes features (s385: probe VEX vs EVEX-VL encodings
// separately; __builtin_cpu_supports returns a bitmask, test != 0)
// and measured autotune (s279) may override the static pick.
// Nothing integrated; foreign-C trust is Jon's decision (s305).
#ifndef PF_DISPATCH_H
#define PF_DISPATCH_H

typedef struct {
  int avx2;
  int vex_vnni256;   // AVX-VNNI (VEX vpdpbusd) — faults on s385 host
  int evex_vnni256;  // AVX512-VNNI VL (EVEX ymm vpdpbusd)
  int evex_vnni512;  // AVX512-VNNI (EVEX zmm vpdpbusd)
} pf_features;

typedef enum {
  PF_PORTABLE,        // Rattle portable path, always available
  PF_AVX2_4,          // maddubs token-blocked B4 (prefill fallback)
  PF_VNNI256_4_VEX,   // prefill B4, VEX encoding
  PF_VNNI256_4_EVEX,  // prefill B4, EVEX-VL encoding
  PF_VNNI512_1,       // per-token 512 (small T / tail rung)
  PF_VNNI512_BLOCKED, // B16 + B8/B4/B2/B1 tails (prefill, T >= thresh)
  PF_VNNI256_1_VEX,   // decode pick where VEX exists (s133)
  PF_VNNI256_1_EVEX,  // decode pick, EVEX-VL encoding
  PF_AVX2_1           // decode fallback
} pf_rung;

// Smallest T routed to blocked prefill. s396 pre-registered rule
// (paired median >= 1.10, range low > 1.0) first met at T=4
// [VM t1 contended]; T=2/T=3 medians/best also win (1.63/1.43
// padded) but ranges straddle 1.0 under quota bursts, so lowering
// to 2 awaits a quiet rerun. Replaces s382's T<8 guess.
#define PF_PREFILL_BLOCKED_MIN_T 4

static inline pf_rung pf_pick_prefill(pf_features f, int T) {
  if (T < 1) return PF_PORTABLE;
  if (f.evex_vnni512)
    return T >= PF_PREFILL_BLOCKED_MIN_T ? PF_VNNI512_BLOCKED
                                         : PF_VNNI512_1;
  if (f.evex_vnni256) return PF_VNNI256_4_EVEX;
  if (f.vex_vnni256) return PF_VNNI256_4_VEX;
  if (f.avx2) return PF_AVX2_4;
  return PF_PORTABLE;
}

// Decode (T=1) regime pick differs from prefill: 256 rung wins
// streaming (s133/s199/s369), 512 only if no 256 encoding exists.
static inline pf_rung pf_pick_decode(pf_features f) {
  if (f.evex_vnni256) return PF_VNNI256_1_EVEX;
  if (f.vex_vnni256) return PF_VNNI256_1_VEX;
  if (f.evex_vnni512) return PF_VNNI512_1;
  if (f.avx2) return PF_AVX2_1;
  return PF_PORTABLE;
}

// Greedy tail plan for PF_VNNI512_BLOCKED: counts of B16/8/4/2/1
// blocks summing to T, at most one block per rung below B16.
typedef struct { int b16, b8, b4, b2, b1; } pf_tail_plan;

static inline pf_tail_plan pf_plan512(int T) {
  pf_tail_plan p = {0, 0, 0, 0, 0};
  if (T < 1) return p;
  p.b16 = T / 16; T %= 16;
  p.b8 = T / 8;   T %= 8;
  p.b4 = T / 4;   T %= 4;
  p.b2 = T / 2;   T %= 2;
  p.b1 = T;
  return p;
}

// Padded-tail rung for remainder r = T % 16 (s395 H12): pad only
// r in {3,5,6,7} (one weight pass beats B2/B1 tail passes);
// r=12 padded lost to greedy B8+B4, r=9..15 stay greedy.
// Returns 0 = use greedy plan for the remainder. Caller pads act
// rows to the rung and discards dummy columns (scratch+copy).
static inline int pf_pad_rung(int r) {
  if (r == 3) return 4;
  if (r == 5 || r == 6 || r == 7) return 8;
  return 0;
}

static inline int pf_plan_tokens(pf_tail_plan p) {
  return 16 * p.b16 + 8 * p.b8 + 4 * p.b4 + 2 * p.b2 + p.b1;
}

#endif
