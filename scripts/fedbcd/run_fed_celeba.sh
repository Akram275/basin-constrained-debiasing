#!/usr/bin/env bash
# Federated CelebA: frozen CLIP ViT-B/32 features + MLP, 100 clients holding whole celebrities (Dirichlet 0.5 over sex), target Attractive.
cd "$(dirname "$0")/../.."
Q=logs/fed_celeba; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
for s in 0 1 2; do T=celeba_attr_s$s
  CUDA_VISIBLE_DEVICES=${GPU:-1} ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs --task celeba --target Attractive --clients 100 --seed $s --rounds 40 --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt
done; echo "ALL DONE $(date)" >> $Q/STATUS.txt
