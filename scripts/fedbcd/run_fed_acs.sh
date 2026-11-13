#!/usr/bin/env bash
# Federated ACS (50 states as clients): FedAvg -> Fed-BCD, vs FairFed, FADE (self / oracle), local penalty, federated Hardt.
cd "$(dirname "$0")/../.."
Q=logs/fed_acs; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
run() { for s in 0 1 2; do CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs --task $T --seed $s --rounds 40 \
          > $Q/${T}_s$s.log 2>&1 && echo "done ${T}_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED ${T}_s$s" >> $Q/STATUS.txt; done; }
( GPU=0 T=income run ) &
( GPU=1 T=employment run ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
