#!/bin/sh
# s706 micro build: shipped TU flags (engine-v20-residue/build.py)
set -eu
cd "$(dirname "$0")/../.."
cc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra \
  -o archive/embed-q6-s706/micro archive/embed-q6-s706/micro.c \
  engine-v20-residue/vnni_decode.c -lm
