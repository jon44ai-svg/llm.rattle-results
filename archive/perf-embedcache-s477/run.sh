#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cc -O3 -march=native -o /tmp/embedcache_s477 "$HERE/embedcache.c"
echo "loadavg before: $(cat /proc/loadavg)"
python3 "$HERE/hits.py"
taskset -c 3 /tmp/embedcache_s477
echo "loadavg after: $(cat /proc/loadavg)"
