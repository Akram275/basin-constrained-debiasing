#!/usr/bin/env bash
# Review 3, W5: is Fed-BCD's gain only more training? FedFB, the local penalty and FedAvg trained for 340 rounds (= Phase 1 40 + 300
# Fed-BCD rounds), metrics every 10 rounds; main_table selects them at total rounds 120,190,270,340 (= 40 + 80,150,230,300).
# One process per (setting, seed, method) -> results/fed_acs/<src>_long_<method>/ ; GPU0, 16 at a time, longest jobs first.
cd "$(dirname "$0")/../.."
Q=logs/long; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
job() { src=$1; meth=$2; shift 2; T=${src}_long_${meth/:/_}; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 340 --ckpt-every 10 --methods $meth --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
export -f job; export Q
L=locreg:1,locreg:3,locreg:10,locreg:30,locreg:100,locreg:300; F=fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
{ for set in "income|--task income" "pubcov|--task pubcov" "bios_surgeon|--task bios --target surgeon --clients 50" \
             "celeba_attr|--task celeba --target Attractive --clients 100" "adult_a0.5|--task adult --alpha 0.5"; do
    name=${set%%|*}; args=${set#*|}
    for m in ${L//,/ } fedavg:0 ${F//,/ }; do for s in 0 1 2; do echo "${name}_s$s $m $args --seed $s"; done; done
  done; } > $Q/jobs.txt
xargs -P 16 -L 1 bash -c 'job "$@"' _ < $Q/jobs.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
