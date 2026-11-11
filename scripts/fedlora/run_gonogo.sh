#!/usr/bin/env bash
# Go/no-go grid: 3 aggregators x 3 alphas x 3 seeds, 20 rounds, 10 clients.
# 4 workers (2 per GPU); each worker takes every 4th job. Logs in logs/gonogo/.
cd "$(dirname "$0")/../.."
mkdir -p logs/gonogo
JOBS=()
for seed in 0 1 2; do for alpha in 0.3 1.0 10.0; do for agg in fedit ffa exact; do
  JOBS+=("$agg $alpha $seed")
done; done; done
NW=4
for w in $(seq 0 $((NW-1))); do
  gpu=$((w % 2))
  (
    for j in $(seq $w $NW $((${#JOBS[@]}-1))); do
      set -- ${JOBS[$j]}
      run="nurse_surgeon_${1}_a${2}_s${3}"
      if [ -f "results/$run/final.json" ]; then continue; fi
      CUDA_VISIBLE_DEVICES=$gpu ${PYTHON:-python} -W ignore -m src.fedlora.fl --agg $1 --alpha $2 --seed $3 \
        --rounds 20 --probes 3 > "logs/gonogo/$run.log" 2>&1
    done
    echo "worker $w done" >> logs/gonogo/STATUS.txt
  ) &
done
wait
echo "ALL DONE $(date)" >> logs/gonogo/STATUS.txt
