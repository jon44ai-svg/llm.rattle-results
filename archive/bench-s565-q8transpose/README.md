# bench-s565-q8transpose — paired candidate bench (s565)

Candidate `engine-v19-kvauto-q8transpose-s565` vs shipped
`engine-v19-kvauto`, both built same tree, pp128/gen32
`--prefill orig-drop --chunk 64`, taskset -c 1 [VM t1],
AB/BA interleaved, load gate load1<5 + OOM retry in run.py.
Hypotheses + checked: candidate README.

Outcome: identity exact (gen128 pin `6f9867799d6f`, Paris,
pad97 identical); speed inconclusive under overnight
contention (load1 up to 15.8, OOM rc=-9 retries, paired pp
1.258 / 0.849 on the 2 complete pairs). Parked quiet gate:
rerun `python3 run.py` when VM idle. Raw: run.log, run_*.txt.
