#!/usr/bin/env bash
# Review W6 control on Bios-LoRA: Phase 1 = 60 FedIT rounds (instead of 20) -> does more training alone remove the gap, and does Fed-BCD
# still help from a more converged theta*? -> results/fed_acs/lora_bios_s<seed>_r60. Process A: FedAvg(60) + post-processing + Phase 2
# (penalty rule lambda 10, 100, switching eps .1). Process B (after A saved the FedAvg adapter): local penalty with 60 rounds.
cd "$(dirname "$0")/../.."
Q=logs/lora_r60; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
A=fedhardt:0.005,fedhardt:0.01,fedhardt:0.02,fedhardt:0.05,fedpen:100,fedpen:10,fedbcd:0.1
B=locreg:10,locreg:100
one() { s=$1; g=$2; T=lora_bios_s${s}_r60
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --rounds 60 --lr2 1e-4 --methods $A --tag $T > $Q/${T}_A.log 2>&1 \
    && echo "done ${T}_A $(date)" >> $Q/STATUS.txt || echo "FAILED ${T}_A" >> $Q/STATUS.txt; }
two() { s=$1; g=$2; T=lora_bios_s${s}_r60
  until [ -f results/fed_acs/$T/adapter_fedavg.pt ]; do sleep 30; done; sleep 20
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --rounds 60 --methods $B --tag $T > $Q/${T}_B.log 2>&1 \
    && echo "done ${T}_B $(date)" >> $Q/STATUS.txt || echo "FAILED ${T}_B" >> $Q/STATUS.txt; }
one 0 0 & one 1 1 & one 2 0 &
two 0 1 & two 1 0 & two 2 1 &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
