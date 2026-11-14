#!/usr/bin/env bash
# Final Fed-BCD configuration: server Adam 3e-3, 300 rounds, checkpoints every 10 rounds; full participation and 10 clients/round.
cd "$(dirname "$0")/../.."
Q=logs/fed_final; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
M=fedbcd:0.01,fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fedbcd:0.01:10,fedbcd:0.03:10,fedbcd:0.1:10,fedbcd:0.3:10
one() { src=$1; shift; T=${src}_final; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( GPU=0; for s in 0 1 2; do one income_s$s --task income --seed $s; one pubcov_s$s --task pubcov --seed $s; done ) &
( GPU=1; for s in 0 1 2; do one adult_a0.5_s$s --task adult --alpha 0.5 --seed $s; one adult_a5_s$s --task adult --alpha 5 --seed $s
  one celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s; done
  until grep -q "ALL DONE" logs/fed_bios/STATUS.txt; do sleep 30; done
  for s in 0 1 2; do one bios_surgeon_s$s --task bios --target surgeon --clients 50 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
