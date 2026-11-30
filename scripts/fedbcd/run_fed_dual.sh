#!/usr/bin/env bash
# Review W2 follow-up: Fed-BCD optimizers on the same schedule as the paper's final config (server Adam 3e-3, 300 rounds, ckpt every 10)
#   fedsplit:eps          switching with separate Adam states for fairness / restore steps
#   feddual:eps:rho       joint step grad U^2 + lam grad L, dual ascent on the loss basin (1+eps) L*
#   feddualacc:delta:rho  same, constraint on certified guard accuracy A >= A* - delta
# -> results/fed_acs/<src>_dual
cd "$(dirname "$0")/../.."
Q=logs/fed_dual; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
M=fedsplit:0.01,fedsplit:0.03,fedsplit:0.1,fedsplit:0.3,feddual:0.01:1,feddual:0.03:1,feddual:0.1:1,feddual:0.3:1
M=$M,feddual:0.01:10,feddual:0.03:10,feddual:0.1:10,feddual:0.3:10
M=$M,feddualacc:0.005:10,feddualacc:0.01:10,feddualacc:0.02:10,feddualacc:0.005:100,feddualacc:0.01:100,feddualacc:0.02:100
one() { src=$1; shift; T=${src}_dual; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( GPU=0; for s in 0 1 2; do one bios_surgeon_s$s --task bios --target surgeon --clients 50 --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one income_s$s --task income --seed $s; one pubcov_s$s --task pubcov --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one adult_a0.5_s$s --task adult --alpha 0.5 --seed $s; one adult_a5_s$s --task adult --alpha 5 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
