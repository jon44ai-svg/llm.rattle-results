#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cc -O3 -march=x86-64-v3 -ffp-contract=off -Wall -Wextra -o bench bench.c -lm
