#!/usr/bin/env bash
# Relaunch of the runs that hit CUDA OOM (small-eps switching, averaged-gap penalty, r60 local penalty), as sequential chains that wait
# for free GPU memory before each job. Methods already logged are skipped by the scripts, so reruns are idempotent.
cd "$(dirname "$0")/../.."
Q=logs/retry; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
waitmem() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)" -gt $2 ]; do sleep 60; done; }
tab() { g=$1; src=$2; kind=$3; shift 3
  case $kind in smalleps) M=fedbcd:0.001,fedbcd:0.003;; ploc) M=fedpenloc:1,fedpenloc:3,fedpenloc:10,fedpenloc:30,fedpenloc:100,fedpenloc:300;; esac
  T=${src}_$kind; mkdir -p results/fed_acs/$T; cp -n results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/; waitmem $g 8000
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
lploc() { g=$1; s=$2; T=lora_bios_s${s}_ploc; waitmem $g 8000
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --lr2 1e-4 --methods fedpenloc:1,fedpenloc:10,fedpenloc:100 --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
( for s in 0 1 2; do tab 0 celeba_attr_s$s smalleps --task celeba --target Attractive --clients 100 --seed $s; done
  for s in 0 1 2; do tab 0 celeba_attr_s$s ploc --task celeba --target Attractive --clients 100 --seed $s; done ) &
( for s in 0 1 2; do tab 0 bios_surgeon_s$s smalleps --task bios --target surgeon --clients 50 --seed $s; done
  for s in 0 1 2; do tab 0 bios_surgeon_s$s ploc --task bios --target surgeon --clients 50 --seed $s; done
  tab 0 adult_a5_s0 smalleps --task adult --alpha 5 --seed 0; tab 0 adult_a0.5_s1 ploc --task adult --alpha 0.5 --seed 1 ) &
( for s in 0 1 2; do tab 1 income_s$s smalleps --task income --seed $s; done
  for s in 0 1 2; do tab 1 income_s$s ploc --task income --seed $s; done ) &
( for s in 0 1 2; do tab 1 pubcov_s$s smalleps --task pubcov --seed $s; done
  for s in 0 1; do tab 1 pubcov_s$s ploc --task pubcov --seed $s; done ) &
( lploc 0 0; lploc 0 2 ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
