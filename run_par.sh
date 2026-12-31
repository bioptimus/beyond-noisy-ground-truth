#!/bin/bash
# usage: run_par.sh SCRIPT ENVVARS... ; runs 4 workers over the PRAD slides, one per core
S=($(python3 -c "import pandas as pd;print(' '.join(pd.read_csv('data/hest_bench/PRAD/prad_samples.csv').sample_id))"))
for w in 0 1 2 3; do
  G=(); for i in "${!S[@]}"; do [ $((i % 4)) -eq $w ] && G+=("${S[$i]}"); done
  python3 -u $1 "${G[@]}" > /tmp/par_$w.log 2>&1 &
done
wait
grep -hv Warn /tmp/par_*.log | grep -E "^\[" 
