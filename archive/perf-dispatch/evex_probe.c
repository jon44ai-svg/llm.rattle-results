// s385 dispatch EVEX probe: which vpdpbusd encodings can dispatch
// actually select on this host? Raw CPUID + XCR0 + builtin, then
// forked children execute each encoding so a faulting rung reports
// SIGILL instead of killing the probe. Baseline x86-64; per-rung
// target attributes. Exactness: u=1 (32 bytes), q=2 -> each dword
// lane sums 4*1*2=8.
#include <cpuid.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static uint64_t xgetbv0(void) {
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return ((uint64_t)hi << 32) | lo;
}

__attribute__((target("avx512vnni,avx512vl")))
static int run_evex_ymm(void) {  // AVX512-VNNI VL form, 256-bit
  __m256i u = _mm256_set1_epi8(1), q = _mm256_set1_epi8(2);
  __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, q);
  int32_t out[8];
  _mm256_storeu_si256((__m256i *)out, acc);
  for (int i = 0; i < 8; i++) if (out[i] != 8) return 2;
  return 0;
}

__attribute__((target("avxvnni")))
static int run_vex_ymm(void) {  // AVX-VNNI VEX form, 256-bit
  __m256i u = _mm256_set1_epi8(1), q = _mm256_set1_epi8(2);
  __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, q);
  int32_t out[8];
  _mm256_storeu_si256((__m256i *)out, acc);
  for (int i = 0; i < 8; i++) if (out[i] != 8) return 2;
  return 0;
}

__attribute__((target("avx512vnni")))
static int run_evex_zmm(void) {  // AVX512-VNNI form, 512-bit
  __m512i u = _mm512_set1_epi8(1), q = _mm512_set1_epi8(2);
  __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, q);
  int32_t out[16];
  _mm512_storeu_si512(out, acc);
  for (int i = 0; i < 16; i++) if (out[i] != 8) return 2;
  return 0;
}

static void probe_child(const char *name, int (*fn)(void)) {
  pid_t pid = fork();
  if (pid == 0) _exit(fn());
  int st = 0;
  waitpid(pid, &st, 0);
  if (WIFEXITED(st))
    printf("%s: exit %d (%s)\n", name, WEXITSTATUS(st),
           WEXITSTATUS(st) == 0 ? "exact" : "WRONG RESULT");
  else if (WIFSIGNALED(st))
    printf("%s: signal %d (%s)\n", name, WTERMSIG(st),
           WTERMSIG(st) == 4 ? "SIGILL" : "other");
  else
    printf("%s: status %d\n", name, st);
}

int main(void) {
  unsigned a, b, c, d;
  __cpuid_count(7, 0, a, b, c, d);
  printf("leaf7.0 EBX=%08x ECX=%08x\n", b, c);
  printf("  AVX512F(EBX.16)=%d AVX512BW(EBX.30)=%d AVX512VL(EBX.31)=%d\n",
         !!(b & (1u << 16)), !!(b & (1u << 30)), !!(b & (1u << 31)));
  printf("  AVX512_VNNI(ECX.11)=%d\n", !!(c & (1u << 11)));
  __cpuid_count(7, 1, a, b, c, d);
  printf("leaf7.1 EAX=%08x AVX_VNNI(EAX.4)=%d\n", a, !!(a & (1u << 4)));
  uint64_t xcr0 = xgetbv0();
  printf("XCR0=%llx ymm_state=%d opmask=%d zmm_hi256=%d hi16_zmm=%d\n",
         (unsigned long long)xcr0, (xcr0 & 0x6) == 0x6,
         !!(xcr0 & (1u << 5)), !!(xcr0 & (1u << 6)), !!(xcr0 & (1u << 7)));
  __builtin_cpu_init();
  printf("builtin avxvnni=%d avx512vnni=%d avx512vl=%d\n",
         __builtin_cpu_supports("avxvnni"),
         __builtin_cpu_supports("avx512vnni"),
         __builtin_cpu_supports("avx512vl"));
  probe_child("evex_ymm (AVX512-VNNI VL)", run_evex_ymm);
  probe_child("vex_ymm  (AVX-VNNI)", run_vex_ymm);
  probe_child("evex_zmm (AVX512-VNNI)", run_evex_zmm);
  return 0;
}
