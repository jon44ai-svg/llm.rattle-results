#!/bin/bash
# Full S1 check: L=3 default, L=2 and L=4 variants (sed the const,
# env for oracle), plus 3 negative controls that MUST fail compare.
set -euo pipefail
cd "$(dirname "$0")"

for l in 3 2 4; do
  echo "== L=$l =="
  L=$l python3 ref.py > ref-l$l.dump
  sed "s/^const L: usize = 3;/const L: usize = $l;/" s1.rt > s1-l$l.rt
  bash build.sh s1-l$l.rt s1-l$l
  ./s1-l$l > rattle-l$l.dump
  python3 compare.py ref-l$l.dump rattle-l$l.dump
done

echo "== negative controls (each must FAIL) =="
for neg in skip_qknorm gqa_interleave rope_interleaved; do
  NEG=$neg python3 ref.py > ref-neg.dump
  if python3 compare.py ref-neg.dump rattle-l3.dump > neg-$neg.log 2>&1; then
    echo "ERROR: NEG=$neg unexpectedly PASSed"; cat neg-$neg.log; exit 1
  else
    echo "NEG=$neg correctly FAILs: $(grep -E 'max_abs|mismatch' neg-$neg.log | head -2 | tr '\n' ' ')"
  fi
done
echo "ALL OK"
