#!/usr/bin/env bash
# Federated RoBERTa-LoRA (Bios nurse/surgeon, 10 clients, Dirichlet 0.3 per cell): FedIT -> Fed-BCD vs fair-FL baselines.
cd "$(dirname "$0")/../.."
Q=logs/fed_lora; mkdir -p $Q; echo "start $(date)" >> $Q/STATUS.txt
one() { s=$1; CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --lr2 1e-4 > $Q/lora_bios_s$s.log 2>&1 \
  && echo "done lora_bios_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED lora_bios_s$s" >> $Q/STATUS.txt; }
( GPU=1; one 0; one 2 ) &
( GPU=0; one 1 ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
