#!/usr/bin/env bash
# Review 11, W4: 340-round FedFB and local penalty (as scripts/run_long.sh) for seeds 3-4, so that the 5-seed paired tests (src/report/pairs5.py)
# take every baseline at the better of its two budgets, as the 3-seed ones. Waits for the Phase-1 models of scripts/run_seeds34.sh.
cd "$(dirname "$0")/../.."
Q=logs/long34; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
job() { src=$1; meth=$2; shift 2; T=${src}_long_${meth/:/_}
  until [ -f results/fed_acs/$src/theta_fedavg.pt ] && grep -q "done ${src} " logs/seeds34/STATUS.txt; do sleep 30; done
  mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  for k in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 340 --ckpt-every 10 --methods $meth --tag $T > $Q/$T.log 2>&1 \
      && grep -q "\] done" $Q/$T.log && { echo "done $T $(date)" >> $Q/STATUS.txt; return; }
    rm -f results/fed_acs/$T/log.jsonl; sleep 120; done; echo "FAILED $T" >> $Q/STATUS.txt; }
export -f job; export Q
L=locreg:1,locreg:3,locreg:10,locreg:30,locreg:100,locreg:300; F=fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
{ for set in "celeba_attr|--task celeba --target Attractive --clients 100" "bios_surgeon|--task bios --target surgeon --clients 50" \
             "income|--task income" "pubcov|--task pubcov" "adult_a0.5|--task adult --alpha 0.5"; do
    name=${set%%|*}; args=${set#*|}
    for m in ${L//,/ } ${F//,/ }; do for s in 3 4; do echo "${name}_s$s $m $args --seed $s"; done; done
  done; } > $Q/jobs.txt
xargs -P 6 -L 1 bash -c 'job "$@"' _ < $Q/jobs.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
