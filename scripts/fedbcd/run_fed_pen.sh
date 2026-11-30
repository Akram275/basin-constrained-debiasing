#!/usr/bin/env bash
# Review W2 ablation: global-penalty fine-tuning from the same theta* (same sums, server Adam 3e-3, 300 rounds, ckpt every 10) -> <tag>_pen
cd "$(dirname "$0")/../.."
Q=logs/fed_pen; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
M=fedpen:1,fedpen:3,fedpen:10,fedpen:30,fedpen:100,fedpen:300
one() { src=$1; shift; T=${src}_pen; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( GPU=0; for s in 0 1 2; do one income_s$s --task income --seed $s; one pubcov_s$s --task pubcov --seed $s
  one bios_surgeon_s$s --task bios --target surgeon --clients 50 --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one adult_a0.5_s$s --task adult --alpha 0.5 --seed $s; one adult_a5_s$s --task adult --alpha 5 --seed $s
  one celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
