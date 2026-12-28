/* s135: repacked R=4 layout feeds the s134 NEON kernel exactly.
 * Fixture (from test_repack.py --fixture): Q4 repacked group 4*152 B,
 * Q6 repacked group 4*276 B, q i8[256], expected S/M/T i32 x4 rows.
 * Deinterleave here is scalar for portability; on aarch64 the same
 * [j][k][row] stride is one ld4 per 16 k. Kernel runs via the s134
 * portable emulation on x86 [VM], real intrinsics on aarch64+dotprod. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../perf-neon/neon_kernel.h"

#define R 4
#define Q4_GROUP (R * 152)
#define Q6_GROUP (R * 276)

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s fixture.bin\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 2; }
    static uint8_t buf[Q4_GROUP + Q6_GROUP + 256 + R * 12];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    if (n != sizeof buf) { printf("FAIL fixture size %zu\n", n); return 1; }
    const uint8_t *q4 = buf, *q6 = buf + Q4_GROUP;
    const int8_t *q = (const int8_t *)(buf + Q4_GROUP + Q6_GROUP);
    const int32_t *exp = (const int32_t *)(buf + Q4_GROUP + Q6_GROUP + 256);

    int16_t bsums[16];
    for (int j = 0; j < 16; j++) {
        int32_t b = 0;
        for (int k = 0; k < 16; k++) b += q[j * 16 + k];
        bsums[j] = (int16_t)b;
    }
    int fails = 0;
    for (int row = 0; row < R; row++) {
        uint8_t qs[128], scales[8], mins[8];
        int8_t c[256], q6scales[16];
        for (int j = 0; j < 8; j++) {
            for (int k = 0; k < 16; k++)
                qs[j * 16 + k] = q4[(j * 16 + k) * R + row];
            scales[j] = q4[128 * R + j * R + row];
            mins[j] = q4[136 * R + j * R + row];
        }
        for (int j = 0; j < 16; j++) {
            for (int k = 0; k < 16; k++)
                c[j * 16 + k] = (int8_t)q6[(j * 16 + k) * R + row];
            q6scales[j] = (int8_t)q6[256 * R + j * R + row];
        }
        int32_t s, m;
        q4k_block_dot_neon(qs, scales, mins, q, bsums, &s, &m);
        int32_t t = q6k_block_dot_neon(c, q6scales, q);
        if (s != exp[row * 3] || m != exp[row * 3 + 1] || t != exp[row * 3 + 2]) {
            printf("FAIL row %d S=%d/%d M=%d/%d T=%d/%d\n", row,
                   s, exp[row * 3], m, exp[row * 3 + 1], t, exp[row * 3 + 2]);
            fails++;
        }
    }
    printf("%s: %d rows, repacked R=4 -> NEON kernel S/M/T exact\n",
           fails ? "FAIL" : "PASS", R);
    return fails ? 1 : 0;
}
