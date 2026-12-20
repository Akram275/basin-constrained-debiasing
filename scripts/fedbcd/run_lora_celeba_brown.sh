#!/usr/bin/env bash
# CelebA-LoRA, Brown_Hair (s = female): CLIP ViT-B/32 + LoRA on the 100 clients and splits of the frozen CelebA setting (Table 3).
# Target rule, fixed after the Attractive grid (scripts/fedbcd/run_lora_celeba.sh) and before any run on the new target: at least 10%
# positives, exact equal opportunity costing at most 0.5 accuracy points with best-case group thresholds on frozen CLIP features
# (src/report/eo_cost.py), then the largest gap (Brown_Hair: .17, cost about 0, against 1.8 points for Attractive).
# Grid of run_lora_celeba.sh plus eps = .01 and lambda = 30 (the grids of the frozen settings).
# Usage: bash scripts/fedbcd/run_lora_celeba_brown.sh "<seed>:<gpu> ..."   (default "0:0 1:1 2:0"). Status logs/lora_celeba_brown/STATUS.txt
cd "$(dirname "$0")/../.."
Q=logs/lora_celeba_brown; mkdir -p $Q; S=$Q/STATUS.txt; echo "start $(date)" >> $S
PY="${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --task celeba --target Brown_Hair --lr2 1e-4 --n-guard 50 --eval-every 10"
P1=fedhardt:0.005,fedhardt:0.01,fedhardt:0.02,fedhardt:0.05
MAIN=fedbcd:0.01,fedbcd:0.03,fedbcd:0.1,fedbcd:0.3,fade:0.1,fadeorc:0.1
BCKA=fairfed:0.1,fairfed:1,fairfedrw:1,locreg:1,locreg:10,locreg:100
BCKB=fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
W3=fedpen:1,fedpen:10,fedpen:30,fedpen:100,fedfair:0.001:0.05,fedfair:0.01:0.05,fedfair:0.1:0.05
run() { s=$1; g=$2; suf=$3; M=$4; extra=$5; T=lora_celeba_brown_s$s$suf; R=results/fed_acs
  mkdir -p $R/$T; [ -n "$suf" ] && cp -n $R/lora_celeba_brown_s$s/adapter_fedavg.pt $R/$T/
  CUDA_VISIBLE_DEVICES=$g $PY --seed $s --methods $M --tag $T $extra > $Q/$T.log 2>&1 \
    && echo "done $T $(date)" >> $S || echo "FAILED $T $(date)" >> $S; }
seed() { s=$1; g=$2
  run $s $g "" $P1 "" || return
  [ -f results/fed_acs/lora_celeba_brown_s$s/adapter_fedavg.pt ] || { echo "FAILED phase1 s$s" >> $S; return; }
  run $s $g "" $MAIN "" &
  run $s $g _bckA $BCKA "--ckpt-every 10" &
  run $s $g _bckB $BCKB "--ckpt-every 10" &
  run $s $g _w3 $W3 "" &
  wait; }
for sg in ${1:-0:0 1:1 2:0}; do seed ${sg%%:*} ${sg##*:} & sleep 30; done
wait; echo "ALL DONE $(date)" >> $S
