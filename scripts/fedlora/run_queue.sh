#!/usr/bin/env bash
# Pull-based job queue over logs/queue/jobs.txt with 4 workers (2 per GPU).
# Waits for the go/no-go grid to finish first. Skips runs that have final.json.
cd "$(dirname "$0")/../.."
Q=logs/queue; mkdir -p $Q; : > $Q/next.idx; echo 0 > $Q/next.idx
until grep -q "ALL DONE" logs/gonogo/STATUS.txt 2>/dev/null; do sleep 120; done
echo "queue start $(date)" >> $Q/STATUS.txt
N=$(wc -l < $Q/jobs.txt)
worker() {
  local gpu=$1
  while true; do
    i=$(flock $Q/lock bash -c "i=\$(cat $Q/next.idx); echo \$((i+1)) > $Q/next.idx; echo \$i")
    [ "$i" -ge "$N" ] && break
    line=$(sed -n "$((i+1))p" $Q/jobs.txt); name=${line%%|*}; args=${line#*|}
    [ -f "results/$name/final.json" ] && continue
    CUDA_VISIBLE_DEVICES=$gpu ${PYTHON:-python} -W ignore -m src.fedlora.fl $args --out $name > $Q/$name.log 2>&1 \
      || echo "FAILED $name" >> $Q/STATUS.txt
  done
}
for w in 0 1 2 3; do worker $((w % 2)) & done
wait
echo "ALL DONE $(date)" >> $Q/STATUS.txt
