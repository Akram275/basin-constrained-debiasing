#!/usr/bin/env bash
# Flat-basin fairness pilot (centralised). Pull-based queue over logs/basin/jobs.txt, NW workers.
# Usage: scripts/run_basin.sh [NW]   (workers alternate GPUs)
cd "$(dirname "$0")/../.."
Q=logs/basin; mkdir -p $Q
{
for s in 0 1 2; do echo "basin_erm_s$s|--p1 erm --seed $s"; done
for s in 0 1 2; do for lam in 0.3 1 3; do echo "basin_joint${lam}_s$s|--joint $lam --seed $s"; done; done
for s in 0 1 2; do echo "basin_sam_s$s|--p1 sam --seed $s"; done
} > $Q/jobs.txt
echo 0 > $Q/next.idx; echo "start $(date)" > $Q/STATUS.txt
N=$(wc -l < $Q/jobs.txt); NW=${1:-2}
worker() {
  while true; do
    i=$(flock $Q/lock bash -c "i=\$(cat $Q/next.idx); echo \$((i+1)) > $Q/next.idx; echo \$i")
    [ "$i" -ge "$N" ] && break
    line=$(sed -n "$((i+1))p" $Q/jobs.txt); name=${line%%|*}; args=${line#*|}
    [ -f "results/$name/summary.json" ] && continue
    CUDA_VISIBLE_DEVICES=$1 ${PYTHON:-python} -W ignore -m src.capacity.basin $args > $Q/$name.log 2>&1 \
      || echo "FAILED $name" >> $Q/STATUS.txt
  done
}
for w in $(seq 0 $((NW-1))); do worker $((w % 2)) & done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
