#!/usr/bin/env bash
# Review W3: published fair-FL baselines with global/federated statistics, same schedule and selection as Fed-BCD -> results/fed_acs/<src>_w3
#   fedfb:alpha            FedFB (Zeng et al.), EO version (Alg. 3), from scratch with the same FL training as the other baselines
#   fedfair:eps:beta       FedFair (Chu et al. 2021) AGP Lagrangian, warm-started from theta*, server Adam 3e-3, 300 rounds, ckpt every 10
#   fedfairsgd:eps         same with the paper's plain step alpha = .05, beta = .05
cd "$(dirname "$0")/../.."
Q=logs/fed_w3; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
M=fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
M=$M,fedfair:0.001:0.05,fedfair:0.01:0.05,fedfair:0.1:0.05,fedfair:0.2:0.05,fedfair:0.001:0.2,fedfair:0.01:0.2,fedfair:0.1:0.2,fedfair:0.2:0.2
M=$M,fedfairsgd:0.001,fedfairsgd:0.01,fedfairsgd:0.1,fedfairsgd:0.2
one() { src=$1; shift; T=${src}_w3; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( GPU=0; for s in 0 1 2; do one bios_surgeon_s$s --task bios --target surgeon --clients 50 --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one income_s$s --task income --seed $s; one pubcov_s$s --task pubcov --seed $s; done ) &
( GPU=0; for s in 0 1 2; do one adult_a0.5_s$s --task adult --alpha 0.5 --seed $s; one adult_a5_s$s --task adult --alpha 5 --seed $s; done ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
