#!/usr/bin/env bash
# Federated Adult (FairFed protocol: Dirichlet(alpha) over sex across 10 clients), alpha 0.5 (strong) and 5 (mild).
cd "$(dirname "$0")/../.."
Q=logs/fed_adult; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
for al in 0.5 5; do for s in 0 1 2; do T=adult_a${al}_s$s
  CUDA_VISIBLE_DEVICES=${GPU:-0} ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs --task adult --alpha $al --seed $s --rounds 40 --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt
done; done; echo "ALL DONE $(date)" >> $Q/STATUS.txt
