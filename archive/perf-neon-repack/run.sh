#!/bin/sh
# s135 checks without a phone: Python round-trip/oracle + C kernel feed
# (s134 NEON emulation on x86 [VM]). No performance is measured here.
set -e
cd "$(dirname "$0")"
python3 test_repack.py --fixture fixture.bin
gcc -O2 -std=c11 -Wall -Wextra -o test_kernel_feed test_kernel_feed.c
./test_kernel_feed fixture.bin
