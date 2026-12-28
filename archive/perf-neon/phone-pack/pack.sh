#!/bin/sh
# s280: build the NEON phone pack (no phone needed here).
# Verifies the x86 oracle checks in temp copies (repo stays clean),
# then stages sources + sha256 manifest into a tarball for the phone.
# Usage: sh pack.sh [out.tar.gz]   (default /tmp/rattle-neon-phone-pack.tar.gz)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NEON=$(dirname "$HERE")
REPACK=$(dirname "$NEON")/perf-neon-repack
OUT=${1:-/tmp/rattle-neon-phone-pack.tar.gz}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

cp -r "$NEON" "$TMP/perf-neon"
rm -rf "$TMP/perf-neon/phone-pack"
cp -r "$REPACK" "$TMP/perf-neon-repack"
sh "$TMP/perf-neon/run.sh" > "$TMP/verify-neon.txt" 2>&1
sh "$TMP/perf-neon-repack/run.sh" > "$TMP/verify-repack.txt" 2>&1
tail -n 2 "$TMP/verify-neon.txt" "$TMP/verify-repack.txt"

mkdir -p "$TMP/pack"
cp "$NEON/neon_kernel.h" "$NEON/test_neon.c" "$NEON/DESIGN.md" \
   "$REPACK/repack.py" "$REPACK/test_repack.py" \
   "$REPACK/test_kernel_feed.c" "$HERE/README.md" \
   "$HERE/run-on-phone.sh" "$TMP/pack/"
(cd "$TMP/pack" && sha256sum ./* > MANIFEST.sha256)
tar -czf "$OUT" -C "$TMP" pack
# s342 final: prove the tarball itself verifies before it ships.
mkdir "$TMP/unpack" && tar -xzf "$OUT" -C "$TMP/unpack"
(cd "$TMP/unpack/pack" && sha256sum -c MANIFEST.sha256)
echo "packed+verified: $OUT"
tar -tzf "$OUT"
