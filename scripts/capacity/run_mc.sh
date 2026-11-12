#!/usr/bin/env bash
# Multi-class Bias in Bios (28 professions): capacity v2 + full baselines/Pareto sweep, then the GGN
# spectrum (curv.py) of each checkpoint. Waits for the nurse/surgeon curv queue to finish first.
cd "$(dirname "$0")/../.."
Q=logs/mc; mkdir -p $Q
until grep -q "ALL DONE" logs/curv/STATUS.txt 2>/dev/null; do sleep 60; done
V="erm_cont,bcd:0.05,bcd:0.1,bcd:0.25,bcd:0.5,bcd:1,cap:0.01,cap:0.1,cap:1,ll:1,ll:3,ll:10,ll:30,ll:100,dbar:0.1,dbar:0.25"
COMMON="--task bios28 --epochs 2 --no-spectrum --eval-every 300 --variants $V"
{
for s in 0 1 2; do echo "bios28_erm_s$s|--p1 erm --seed $s"; done
echo "bios28_sam0.2_s0|--p1 sam --rho 0.2 --seed 0"
} > $Q/jobs.txt
echo 0 > $Q/next.idx; echo "start $(date)" > $Q/STATUS.txt
N=$(wc -l < $Q/jobs.txt); NW=${1:-3}
worker() {
  while true; do
    i=$(flock $Q/lock bash -c "i=\$(cat $Q/next.idx); echo \$((i+1)) > $Q/next.idx; echo \$i")
    [ "$i" -ge "$N" ] && break
    line=$(sed -n "$((i+1))p" $Q/jobs.txt); name=${line%%|*}; args=${line#*|}
    if [ ! -f "results/cap_$name/summary.json" ]; then
      CUDA_VISIBLE_DEVICES=$1 ${PYTHON:-python} -W ignore -m src.capacity.capacity $args $COMMON > $Q/cap_$name.log 2>&1 \
        || { echo "FAILED cap_$name" >> $Q/STATUS.txt; continue; }
    fi
    echo "done cap_$name $(date)" >> $Q/STATUS.txt
    CUDA_VISIBLE_DEVICES=$1 ${PYTHON:-python} -W ignore -m src.capacity.curv --run $name --mode spectrum > $Q/spec_$name.log 2>&1 \
      && echo "done spec_$name $(date)" >> $Q/STATUS.txt || echo "FAILED spec_$name" >> $Q/STATUS.txt
  done
}
for w in $(seq 0 $((NW-1))); do worker $((w % 2)) & done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
