#!/bin/bash
# s522 attempt4: stricter quiet gate. Attempts 1-3 aborted: depth-method/
# contention, OOM rc-9, nonstationary steal (r1 tg ratio 0.154 contended).
# Gate: load1<2.0 on 3 consecutive 20s checks AND MemAvailable>1.2GB (fair6 paired sane at load 2.5->1.5).
# Max wait 25 min, then run regardless and label contended.
ok=0
for i in $(seq 1 75); do
  L=$(cut -d' ' -f1 /proc/loadavg); A=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  echo "$(date -u +%H:%M:%S) wait $i load1=$L avail_kb=$A ok=$ok"
  if awk "BEGIN{exit !($L<2.0 && $A>1200000)}"; then ok=$((ok+1)); else ok=0; fi
  if [ "$ok" -ge 3 ]; then break; fi
  sleep 20
done
echo "gate_ok=$ok load1=$(cut -d' ' -f1 /proc/loadavg)"
cd ~/workspace/llm-rattle-s522 && timeout 900 python3 bench-s522-decode-ctx512/run.py
echo "run_rc=$?"
