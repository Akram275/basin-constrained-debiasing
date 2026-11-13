#!/usr/bin/env bash
# ACSIncome (CA 2018, Black vs white, EOD) go/no-go: exact-curvature theory check + methods, 5 seeds.
cd "$(dirname "$0")/../.."
Q=logs/acs; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
run() { for s in "$@"; do CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.acs --wd 1e-3 --seed $s > $Q/s$s.log 2>&1 \
          && echo "done s$s $(date)" >> $Q/STATUS.txt || echo "FAILED s$s" >> $Q/STATUS.txt; done; }
GPU=0 run 0 2 4 &
GPU=1 run 1 3 &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
