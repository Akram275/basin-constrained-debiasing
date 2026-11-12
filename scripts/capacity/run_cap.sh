#!/usr/bin/env bash
# Capacity experiment v2 (src/capacity/capacity.py). Pull-based queue, NW workers alternating GPUs.
cd "$(dirname "$0")/../.."
Q=logs/cap; mkdir -p $Q
{
for s in 0 1 2; do echo "cap_erm_s$s|--p1 erm --seed $s"; done
for s in 0 1 2; do echo "cap_sam0.2_s$s|--p1 sam --rho 0.2 --seed $s"; done
for s in 0 1 2; do echo "cap_sam0.5_s$s|--p1 sam --rho 0.5 --seed $s"; done
} > $Q/jobs.txt
echo 0 > $Q/next.idx; echo "start $(date)" > $Q/STATUS.txt
N=$(wc -l < $Q/jobs.txt); NW=${1:-4}
worker() {
  while true; do
    i=$(flock $Q/lock bash -c "i=\$(cat $Q/next.idx); echo \$((i+1)) > $Q/next.idx; echo \$i")
    [ "$i" -ge "$N" ] && break
    line=$(sed -n "$((i+1))p" $Q/jobs.txt); name=${line%%|*}; args=${line#*|}
    [ -f "results/$name/summary.json" ] && continue
    CUDA_VISIBLE_DEVICES=$1 ${PYTHON:-python} -W ignore -m src.capacity.capacity $args > $Q/$name.log 2>&1 \
      || echo "FAILED $name" >> $Q/STATUS.txt
  done
}
for w in $(seq 0 $((NW-1))); do worker $((w % 2)) & done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
