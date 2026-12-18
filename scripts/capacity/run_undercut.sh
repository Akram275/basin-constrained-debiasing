#!/usr/bin/env bash
# Review round 7, W2: undercut robustness (src/capacity/undercut.py), GPU1, 3 jobs in parallel.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD
: > logs/undercut/STATUS.txt
{
  for s in 0 1 2; do echo "fed income $s"; echo "fed pubcov $s"; done
  for p in income pubcov celeba_attr bios_surgeon adult_a0.5; do for s in 0 1 2 3 4; do echo "central $p $s"; done; done
} | xargs -P 3 -L 1 bash -c 'k=$0; p=$1; s=$2; log=logs/undercut/${k}_${p}_s${s}.log
  if ${PYTHON:-python} -W ignore -m src.capacity.undercut --kind $k --only $p --seeds $s > $log 2>&1; then echo "done $k $p $s" >> logs/undercut/STATUS.txt
  else echo "FAILED $k $p $s" >> logs/undercut/STATUS.txt; fi'
echo "ALL DONE" >> logs/undercut/STATUS.txt
