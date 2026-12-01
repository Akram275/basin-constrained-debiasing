#!/usr/bin/env bash
# Trim the Bios-LoRA Phase-2 grid: per seed, wait until fedpen:10 is logged, kill that p2 process, relaunch with the trimmed list
# (fed_lora skips methods already in the log).
cd "$(dirname "$0")/../.."
Q=logs/fed_lora_w3
P2=fedpen:1,fedpen:10,fedpen:100,fedfair:0.001:0.05,fedfair:0.01:0.05,fedfair:0.1:0.05,fedfairsgd:0.01
trim() { s=$1; g=$2; T=lora_bios_s${s}_w3
  until grep -q '"fedpen:10"' results/fed_acs/$T/log.jsonl 2>/dev/null; do sleep 30; done
  pid=$(pgrep -f "[f]ed_lora --seed $s --lr2 1e-4 --methods fedpen:1,"); [ -n "$pid" ] && kill $pid; sleep 5
  echo "trimmed $T (killed $pid) $(date)" >> $Q/STATUS.txt
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --lr2 1e-4 --methods $P2 --tag $T > $Q/${T}_p2b.log 2>&1 \
    && echo "done ${T}_p2b $(date)" >> $Q/STATUS.txt || echo "FAILED ${T}_p2b" >> $Q/STATUS.txt; }
trim 0 0 & trim 1 1 & trim 2 0 &
wait; echo "TRIM DONE $(date)" >> $Q/STATUS.txt
