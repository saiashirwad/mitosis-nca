#!/usr/bin/env bash
# C9a eval-only sweep: adaptive repel_r on v4_ptsG (fitted field and points+fill). Output runs/bench/c9a_*.json
cd "$(dirname "$0")/.."
PY=.venv/bin/python
P="--field-mode points --pc-radius 0.095 --pc-width 0.05 --fill-attract 1.5 --fill-k 128 --fill-rho 1.5"
C=1.618
run() { name=$1; shift; $PY scripts/bench.py --ckpt runs/v4_ptsG/model.pt --seeds 3 --out runs/bench/c9a_$name.json "$@" > runs/logs/c9a_$name.log 2>&1; echo done $name; }
run fit_shrink  --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.11
run fit_two     --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.14
run pf_shrink   $P --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.11
run pf_two      $P --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.14
run pf_shrink_fs $P --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.11 --adapt-fill
run pf_two_fs   $P --adapt-c $C --adapt-lo 0.06 --adapt-hi 0.14 --adapt-fill
