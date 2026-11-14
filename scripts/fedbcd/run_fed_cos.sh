#!/usr/bin/env bash
# Fed-BCD with a cosine-decayed server step (overshoot ablation).
# Usage: SEEDS="0" scripts/run_fed_beta.sh
cd "$(dirname "$0")/../.."
Q=logs/fed_cos; mkdir -p $Q; echo "start $(date) seeds ${SEEDS:-0}" >> $Q/STATUS.txt
M=fedbcd:0.01,fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fedbcd:0.01:10,fedbcd:0.03:10,fedbcd:0.1:10,fedbcd:0.3:10
one() { src=$1; b=$2; shift 2; T=${src}_cos; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --lr2-sched cos --eval-every 10 \
    --methods $M --tag $T > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( GPU=0; for s in ${SEEDS:-0}; do one income_s$s x --task income --seed $s; one pubcov_s$s x --task pubcov --seed $s
  one bios_surgeon_s$s x --task bios --target surgeon --clients 50 --seed $s; done ) &
( GPU=1; for s in ${SEEDS:-0}; do one adult_a0.5_s$s x --task adult --alpha 0.5 --seed $s
  one celeba_attr_s$s x --task celeba --target Attractive --clients 100 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
