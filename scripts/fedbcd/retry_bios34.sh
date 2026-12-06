#!/usr/bin/env bash
# Retry of the Bios jobs of scripts/run_seeds34.sh and scripts/run_long34.sh that hit CUDA OOM on the shared GPU 0
# (same arguments, GPU 1, 3 at a time). Status in logs/retry34/STATUS.txt.
cd "$(dirname "$0")/../.."
Q=logs/retry34; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
A="--task bios --target surgeon --clients 50"
go() { T=$1; shift; for k in 1 2 3; do
    CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --tag $T > $Q/$T.log 2>&1 && grep -q "\] done" $Q/$T.log \
      && { echo "done $T $(date)" >> $Q/STATUS.txt; return 0; }
    rm -f results/fed_acs/$T/log.jsonl; sleep 120; done; echo "FAILED $T" >> $Q/STATUS.txt; }
job() { T=$1; s=$(echo $T | sed -E 's/.*_s([0-9])_.*/\1/'); src=bios_surgeon_s$s; mkdir -p results/fed_acs/$T
  cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  case $T in
    *_pen_*)  go $T $A --seed $s --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods fedpen:${T##*_} ;;
    *_ft_ftloc_*) go $T $A --seed $s --rounds 40 --rounds2 300 --methods ftloc:${T##*_} ;;
    *_bckA) go $T $A --seed $s --rounds 40 --ckpt-every 10 --methods locreg:1,locreg:3,locreg:10,locreg:30,locreg:100,locreg:300 ;;
    *_bckB) go $T $A --seed $s --rounds 40 --ckpt-every 10 --methods fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1 ;;
    *_long_*) m=${T#*_long_}; go $T $A --seed $s --rounds 340 --ckpt-every 10 --methods ${m/_/:} ;;
  esac; }
export -f go job; export Q A
{ grep FAILED logs/seeds34/STATUS.txt; grep FAILED logs/long34/STATUS.txt; } | awk '{print $2}' | grep bios | sort -u > $Q/jobs.txt
xargs -P 3 -L 1 bash -c 'job "$@"' _ < $Q/jobs.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
