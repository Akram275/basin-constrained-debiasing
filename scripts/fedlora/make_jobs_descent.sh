#!/usr/bin/env bash
# Writes logs/queue/jobs.txt: "<run name>|<fl.py args>". Order = priority.
cd "$(dirname "$0")/../.."; mkdir -p logs/queue
COMMON="--agg fedit --rounds 20 --holdout 0.15"
{
# A. fairness descent, small/moderate drift
for seed in 0 1 2; do for alpha in 1.0 10.0; do for w in fedavg fade_loc fade_glob secure; do
  echo "desc_${w}_a${alpha}_s${seed}|$COMMON --alpha $alpha --seed $seed --weighting $w --probes -1"
done; done; done
# B. mirrored partition (opposing biases); FedAvg runs keep the linearity probes
for seed in 0 1 2; do for w in fedavg fade_loc fade_glob secure; do
  p=-1; [ $w = fedavg ] && p=3
  echo "mirror_${w}_s${seed}|$COMMON --partition mirror --anti-frac 0.3 --leak 0.02 --seed $seed --weighting $w --probes $p"
done; done
# C. fairness descent, strong heterogeneity
for seed in 0 1 2; do for w in fedavg fade_loc fade_glob secure; do
  echo "desc_${w}_a0.3_s${seed}|$COMMON --alpha 0.3 --seed $seed --weighting $w --probes -1"
done; done
} > logs/queue/jobs.txt
wc -l logs/queue/jobs.txt
