#!/usr/bin/env bash
# Fed-BCD rerun with fine checkpoints (every 20 rounds, 1000 rounds) for selection-split stopping; reuses each run's FedAvg model.
cd "$(dirname "$0")/../.."
Q=logs/fed_sel; mkdir -p $Q
M=fedbcd:0.01,fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fedbcd:0.03:10,fedbcd:0.1:10
one() {  # $1 = source tag, rest = task args
  src=$1; shift; T=${src}_ee20; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 1000 --eval-every 20 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
echo "start $(date)" > $Q/STATUS.txt
( GPU=0; for s in 0 1 2; do one income_s$s --task income --seed $s; one pubcov_s$s --task pubcov --seed $s; done ) &
( GPU=1; for s in 0 1 2; do for al in 0.5 5; do one adult_a${al}_s$s --task adult --alpha $al --seed $s; done
  one celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
