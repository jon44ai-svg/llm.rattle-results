#!/bin/sh
# s134 checks available without a phone:
#  1. x86 [VM]: build kernel via portable NEON emulation, oracle-check.
#  2. clang aarch64 syntax-check of the real intrinsics path
#     (-nostdinc + clang's own headers; no cross libc needed).
# Neither measures phone performance; see DESIGN.md.
set -e
cd "$(dirname "$0")"

gcc -O2 -std=c11 -Wall -Wextra -o test_neon test_neon.c
./test_neon

CLANG_INC=$(clang -print-resource-dir)/include
clang --target=aarch64-linux-gnu -march=armv8.2-a+dotprod \
    -nostdinc -I"$CLANG_INC" -fsyntax-only -Wall -Wextra \
    -x c neon_kernel.h
echo "aarch64 dotprod syntax-check: OK"
