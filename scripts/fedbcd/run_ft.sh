#!/usr/bin/env bash
# Review 10: post-hoc federated fine-tuning baselines with LOCAL steps (src/fedbcd/fed_acs.py fedft): ftloc = local gap penalty, ftglob = pooled-gap
# gradient share. Same lambda grid, 300 rounds, checkpoints 80/150/230/300 and 1.3 L* certificate as the penalty rule of Table 2.
# One process per (setting, seed, method) -> results/fed_acs/<src>_ft_<method>/ ; GPU0, 12 at a time, longest settings first, 3 tries.
cd "$(dirname "$0")/../.."
Q=logs/ft; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
job() { src=$1; meth=$2; shift 2; T=${src}_ft_${meth/:/_}; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  for k in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --methods $meth --tag $T > $Q/$T.log 2>&1 \
      && grep -q "\] done" $Q/$T.log && { echo "done $T $(date)" >> $Q/STATUS.txt; return; }
    rm -f results/fed_acs/$T/log.jsonl; sleep 120
  done; echo "FAILED $T" >> $Q/STATUS.txt; }
export -f job; export Q
{ for set in "income|--task income" "pubcov|--task pubcov" "bios_surgeon|--task bios --target surgeon --clients 50" \
             "celeba_attr|--task celeba --target Attractive --clients 100" "adult_a0.5|--task adult --alpha 0.5"; do
    name=${set%%|*}; args=${set#*|}
    for b in ftloc ftglob; do for l in 1 3 10 30 100 300; do for s in 0 1 2; do echo "${name}_s$s $b:$l $args --seed $s"; done; done; done
  done; } > $Q/jobs.txt
xargs -P 12 -L 1 bash -c 'job "$@"' _ < $Q/jobs.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
