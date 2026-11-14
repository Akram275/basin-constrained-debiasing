#!/usr/bin/env bash
# Federated Bias in Bios: frozen mpnet embeddings + MLP, surgeon vs rest, s = female, 50 clients Dirichlet(0.5) over gender.
cd "$(dirname "$0")/../.."
Q=logs/fed_bios; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
for s in 0 1 2; do T=bios_surgeon_s$s
  CUDA_VISIBLE_DEVICES=${GPU:-1} ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs --task bios --target surgeon --clients 50 --seed $s --rounds 40 \
    --rounds2 1000 --eval-every 20 --tag $T > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt
done; echo "ALL DONE $(date)" >> $Q/STATUS.txt
