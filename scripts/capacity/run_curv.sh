#!/usr/bin/env bash
# GGN capacity spectra + Pareto sweeps from saved Phase-1 checkpoints (src/capacity/curv.py). NW workers alternating GPUs.
# Jobs whose checkpoint does not exist yet wait for results/cap_<run>/summary.json.
cd "$(dirname "$0")/../.."
Q=logs/curv; mkdir -p $Q
{
for r in erm_s0 erm_s1 erm_s2 sam0.2_s0; do echo "spec_$r|--run $r --mode spectrum"; done
for r in erm_s0 erm_s1 erm_s2 sam0.2_s0; do echo "pareto_$r|--run $r --mode pareto"; done
for r in sam0.2_s1 sam0.2_s2; do echo "spec_$r|--run $r --mode spectrum"; echo "pareto_$r|--run $r --mode pareto"; done
} > $Q/jobs.txt
echo 0 > $Q/next.idx; echo "start $(date)" > $Q/STATUS.txt
N=$(wc -l < $Q/jobs.txt); NW=${1:-3}
worker() {
  while true; do
    i=$(flock $Q/lock bash -c "i=\$(cat $Q/next.idx); echo \$((i+1)) > $Q/next.idx; echo \$i")
    [ "$i" -ge "$N" ] && break
    line=$(sed -n "$((i+1))p" $Q/jobs.txt); name=${line%%|*}; args=${line#*|}
    run=$(echo "$args" | awk '{print $2}')
    until [ -f "results/cap_$run/summary.json" ]; do sleep 60; done
    CUDA_VISIBLE_DEVICES=$1 ${PYTHON:-python} -W ignore -m src.capacity.curv $args > $Q/$name.log 2>&1 \
      || echo "FAILED $name" >> $Q/STATUS.txt
  done
}
for w in $(seq 0 $((NW-1))); do worker $((w % 2)) & done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
