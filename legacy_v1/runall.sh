#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do
  for m in twin ar fc; do [ -f res_${m}_s${s}_W60.npz ] && [ $s != 0 -o $m != twin ] && continue; python3 twin.py $m $s 60 6 > log_${m}_s${s}_W60.txt 2>&1; done
done
for s in 0 1 2; do for W in 30 120; do python3 twin.py twin $s $W 6 > log_twin_s${s}_W${W}.txt 2>&1; done; done
echo ALLDONE > done.flag
