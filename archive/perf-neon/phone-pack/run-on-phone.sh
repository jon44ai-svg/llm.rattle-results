#!/bin/sh
# s280: run ON the phone (Termux or adb shell with a compiler).
# Correctness first (oracle exact), then report CPU features.
# No performance claim is made by this script; timing gates are in
# README.md and need a quiet, plugged-in, cooled-down device.
set -eu
cd "$(dirname "$0")"
sha256sum -c MANIFEST.sha256
echo "--- cpu ---"
grep -m1 -E "^(Hardware|model name)" /proc/cpuinfo || true
grep -m1 "^Features" /proc/cpuinfo || true
if grep -qm1 "asimddp" /proc/cpuinfo; then
  echo "dotprod (asimddp): present"
else
  echo "dotprod (asimddp): ABSENT - SDOT path will not run; stop here"
  exit 1
fi
CC=${CC:-cc}
"$CC" -O2 -std=c11 -Wall -Wextra -march=armv8.2-a+dotprod \
  -o test_neon test_neon.c
./test_neon | tee results-phone.txt
echo "phone correctness: done (see results-phone.txt)"
