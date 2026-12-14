cd "$(dirname "$0")"
for H in 64 32 128; do for LR in 0.001 0.003; do
  python twin2.py twin 0 60 $H $LR 15 hpo > hpo/log_twin_h${H}_lr${LR}.txt 2>&1
done; done
touch hpo/done
