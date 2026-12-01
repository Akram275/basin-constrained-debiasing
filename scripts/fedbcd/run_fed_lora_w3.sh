#!/usr/bin/env bash
# Review W2/W3 on Bios-LoRA: global penalty, FedFair (Adam and plain-step), FedFB, same Phase-2 schedule as Fed-BCD (lr2 1e-4, 150 rounds,
# ckpt every 10) -> results/fed_acs/lora_bios_s<seed>_w3. Two processes per seed (Phase-2 methods / FedFB) appending to the same log.
cd "$(dirname "$0")/../.."
Q=logs/fed_lora_w3; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
P2=fedpen:1,fedpen:10,fedpen:100,fedpen:1000,fedfair:0.001:0.05,fedfair:0.01:0.05,fedfair:0.1:0.05,fedfair:0.01:0.2,fedfairsgd:0.001,fedfairsgd:0.01,fedfairsgd:0.1
FB=fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
one() { s=$1; g=$2; M=$3; k=$4; T=lora_bios_s${s}_w3; mkdir -p results/fed_acs/$T; cp -n results/fed_acs/lora_bios_s$s/adapter_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --lr2 1e-4 --methods $M --tag $T > $Q/${T}_$k.log 2>&1 \
    && echo "done ${T}_$k $(date)" >> $Q/STATUS.txt || echo "FAILED ${T}_$k" >> $Q/STATUS.txt; }
one 0 0 $P2 p2 & sleep 60; one 0 0 $FB fb &
one 1 1 $P2 p2 & sleep 60; one 1 1 $FB fb &
one 2 0 $P2 p2 & sleep 60; one 2 1 $FB fb &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
