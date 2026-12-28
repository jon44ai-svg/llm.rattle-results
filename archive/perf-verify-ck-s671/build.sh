#!/bin/bash
# s671 verify candidate build: transform v20 + TU from shipped dir.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/kl-verify-671}"
mkdir -p "$OUT"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cp "$HERE/../engine-v20-vnni/build.py" "$OUT/build.py"
python3 - "$OUT/build.py" "$HERE" <<'EOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); s = p.read_text()
s = s.replace('HERE = os.path.dirname(os.path.abspath(__file__))',
              f'HERE = "{sys.argv[2]}"')
s = s.replace('os.path.join(HERE, "engine.rt")',
              'os.path.join(HERE, "engine_verify.rt")')
s = s.replace('os.path.join(HERE, f"{tu}.c")',
              'os.path.join(HERE, "..", "engine-v20-vnni", f"{tu}.c")')
s = s.replace('OUT = os.environ.get("OUT", "/tmp/vnni-decode")',
              'OUT = os.environ.get("OUT", "/tmp/kl-verify-671")')
p.write_text(s)
EOF
OUT="$OUT" python3 "$OUT/build.py" 2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT/engine_v20vnni"
