#!/usr/bin/env bash
# 28-class Bios, Phase 2 only from saved theta*: fairness set = half of the dev split (unseen by theta*),
# selection on the other half (logged as 'val'). Output: results/cap_bios28_erm_s*/devfair/
cd "$(dirname "$0")/../.."
Q=logs/devfair; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
V="bcd:0.05,bcd:0.1,bcd:0.25,bcd:0.5,bcd:1,dbar:0.1,dbar:0.25,ll:3,ll:10,ll:30,ll:100"
GPU=${GPU:-0}
for s in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.capacity.curv --run bios28_erm_s$s --mode pareto \
      --fd-source dev --eval-every 100 --out-sub devfair --variants $V > $Q/erm_s$s.log 2>&1 \
    && echo "done erm_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED erm_s$s" >> $Q/STATUS.txt ) &
done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
