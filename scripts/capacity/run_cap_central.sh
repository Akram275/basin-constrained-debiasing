#!/usr/bin/env bash
# Basin restructure, test B: centralized capacity validation on the five frozen-feature settings (src/capacity/cap_central.py), 5 seeds, GPU 1.
cd "$(dirname "$0")/../.."
Q=logs/capc; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
one() { p=$1; for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.capacity.cap_central --only $p --seeds $s >> $Q/$p.log 2>&1 \
    && echo "done $p s$s $(date)" >> $Q/STATUS.txt || echo "FAILED $p s$s" >> $Q/STATUS.txt; done; }
export -f one; export Q
printf "%s\n" adult_a0.5 income pubcov celeba_attr bios_surgeon | xargs -P 3 -I{} bash -c 'one {}'
echo "ALL DONE $(date)" >> $Q/STATUS.txt
