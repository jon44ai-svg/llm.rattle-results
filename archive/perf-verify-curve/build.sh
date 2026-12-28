#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra -o verify_curve verify_curve.c -lm
echo built ./verify_curve
