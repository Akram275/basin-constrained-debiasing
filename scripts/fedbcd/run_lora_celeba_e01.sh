#!/bin/bash
# CelebA-LoRA: complete the Fed-BCD grid to that of the frozen settings (switching rule eps = .01, penalty rule lambda = 30).
# Appends to the tags of scripts/fedbcd/run_lora_celeba.sh (same Phase-1 adapter, methods already logged are skipped).
cd "$(dirname "$0")/../.."
Q=logs/lora_celeba; S=$Q/STATUS_e01.txt; echo "start $(date)" >> $S
PY="${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --task celeba --lr2 1e-4 --n-guard 50 --eval-every 10"
run() { s=$1; g=$2; suf=$3; M=$4; T=lora_celeba_s$s$suf
  CUDA_VISIBLE_DEVICES=$g $PY --seed $s --methods $M --tag $T > $Q/${T}_e01.log 2>&1 \
    && echo "done $T $M $(date)" >> $S || echo "FAILED $T $M $(date)" >> $S; }
run 0 0 "" fedbcd:0.01 & run 1 0 "" fedbcd:0.01 & run 2 0 "" fedbcd:0.01 &
run 0 0 _w3 fedpen:30 & run 1 1 _w3 fedpen:30 & run 2 1 _w3 fedpen:30 &
wait; echo "ALL DONE $(date)" >> $S
