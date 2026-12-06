#!/usr/bin/env bash
# Review 11, W2 (is Fed-BCD finishing an under-trained model?): Fed-BCD from a converged start. (A) FedAvg trained for 340 rounds
# (as scripts/run_long.sh) and saved at round 340 -> results/fed_acs/<src>_cv/theta_start.pt; (B) from it, the penalty grid and the
# switching rule at every slack with the paper's Phase-2 settings, one job per value -> <src>_cvpen_<lam>, <src>_cvsw_<eps>.
# Seed 0 of the five frozen-encoder settings. GPU 1. Analysis: src/capacity/conv_start.py
cd "$(dirname "$0")/../.."
Q=logs/conv; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
go() { T=$1; shift; for k in 1 2 3; do
    CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --tag $T > $Q/$T.log 2>&1 && grep -q "\] done" $Q/$T.log \
      && { echo "done $T $(date)" >> $Q/STATUS.txt; return 0; }
    rm -f results/fed_acs/$T/log.jsonl; sleep 120; done; echo "FAILED $T" >> $Q/STATUS.txt; return 1; }
jobA() { src=$1; shift; T=${src}_cv; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  go $T "$@" --rounds 340 --ckpt-every 10 --save-theta-at 340 --methods fedavg:0; }
jobB() { src=$1; kind=$2; par=$3; shift 3
  case $kind in pen) T=${src}_cvpen_$par; M=fedpen:$par ;; sw) T=${src}_cvsw_$par; M=fedbcd:$par ;; esac
  mkdir -p results/fed_acs/$T; cp results/fed_acs/${src}_cv/theta_start.pt results/fed_acs/$T/theta_fedavg.pt
  go $T "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M; }
export -f go jobA jobB; export Q
SETS=("income_s0|--task income" "pubcov_s0|--task pubcov" "adult_a0.5_s0|--task adult --alpha 0.5"
      "celeba_attr_s0|--task celeba --target Attractive --clients 100" "bios_surgeon_s0|--task bios --target surgeon --clients 50")
for set in "${SETS[@]}"; do echo "${set%%|*} ${set#*|} --seed 0"; done > $Q/jobsA.txt
xargs -P 5 -L 1 bash -c 'jobA "$@"' _ < $Q/jobsA.txt
{ for set in "${SETS[@]}"; do n=${set%%|*}; a=${set#*|}; [ -f results/fed_acs/${n}_cv/theta_start.pt ] || continue
    for l in 1 3 10 30 100 300; do echo "$n pen $l $a --seed 0"; done
    for e in 0.001 0.003 0.01 0.03 0.1 0.3; do echo "$n sw $e $a --seed 0"; done; done; } > $Q/jobsB.txt
xargs -P 6 -L 1 bash -c 'jobB "$@"' _ < $Q/jobsB.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
