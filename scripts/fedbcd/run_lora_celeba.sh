#!/usr/bin/env bash
# CelebA-LoRA (CLIP ViT-B/32 + LoRA, Attractive, s = female) on the 100 clients and splits of the frozen-CLIP CelebA setting:
# the grid of Bios-LoRA in Table 3 (scripts/fedbcd/run_fed_lora.sh, run_bck.sh, run_fed_lora_w3.sh), same rounds (20 + 150), lr2 1e-4,
# checkpoints every 10 rounds; guard set 50 per client (100 clients, about 5000 in total, as 10 x 500 on Bios-LoRA).
# Per seed: Phase 1 (+ federated post-processing), then 4 processes from its adapter:
#   main  = switching rule (fedbcd), FADE self / oracle reports      -> results/fed_acs/lora_celeba_s<s>
#   bckA  = FairFed, FairFed + reweighing, local penalty (ckpt 10)    -> lora_celeba_s<s>_bckA
#   bckB  = FedFB (ckpt 10)                                           -> lora_celeba_s<s>_bckB
#   w3    = penalty rule (fedpen), FedFair                            -> lora_celeba_s<s>_w3
# Usage: bash scripts/fedbcd/run_lora_celeba.sh "<seed>:<gpu> ..."   (default "0:1 1:1 2:0"). Status logs/lora_celeba/STATUS.txt
cd "$(dirname "$0")/../.."
Q=logs/lora_celeba; mkdir -p $Q; S=$Q/STATUS.txt; echo "start $(date)" >> $S
PY="${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --task celeba --lr2 1e-4 --n-guard 50 --eval-every 10"
P1=fedhardt:0.005,fedhardt:0.01,fedhardt:0.02,fedhardt:0.05
MAIN=fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fade:0.1,fadeorc:0.1
BCKA=fairfed:0.1,fairfed:1,fairfedrw:1,locreg:1,locreg:10,locreg:100
BCKB=fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
W3=fedpen:1,fedpen:10,fedpen:100,fedfair:0.001:0.05,fedfair:0.01:0.05,fedfair:0.1:0.05
run() { s=$1; g=$2; suf=$3; M=$4; extra=$5; T=lora_celeba_s$s$suf; R=results/fed_acs
  mkdir -p $R/$T; [ -n "$suf" ] && cp -n $R/lora_celeba_s$s/adapter_fedavg.pt $R/$T/
  CUDA_VISIBLE_DEVICES=$g $PY --seed $s --methods $M --tag $T $extra > $Q/$T.log 2>&1 \
    && echo "done $T $(date)" >> $S || echo "FAILED $T $(date)" >> $S; }
seed() { s=$1; g=$2
  run $s $g "" $P1 "" || return
  [ -f results/fed_acs/lora_celeba_s$s/adapter_fedavg.pt ] || { echo "FAILED phase1 s$s" >> $S; return; }
  run $s $g "" $MAIN "" &
  run $s $g _bckA $BCKA "--ckpt-every 10" &
  run $s $g _bckB $BCKB "--ckpt-every 10" &
  run $s $g _w3 $W3 "" &
  wait; }
for sg in ${1:-0:1 1:1 2:0}; do seed ${sg%%:*} ${sg##*:} & sleep 30; done
wait; echo "ALL DONE $(date)" >> $S
