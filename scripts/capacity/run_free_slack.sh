#!/usr/bin/env bash
# Review round 5, W1: direct free-slack measurement (src/capacity/free_slack.py) at the 18 FedAvg and 25 centralized models, GPU1, 3 in parallel.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD
J=logs/free_slack/jobs.txt; : > $J
for p in income pubcov adult_a0.5 adult_a5 celeba_attr bios_surgeon; do for s in 0 1 2; do echo "fed $p $s" >> $J; done; done
for p in income pubcov adult_a0.5 celeba_attr bios_surgeon; do for s in 0 1 2 3 4; do echo "central $p $s" >> $J; done; done
: > logs/free_slack/STATUS.txt
cat $J | xargs -P 3 -L 1 bash -c 'if ${PYTHON:-python} -W ignore -m src.capacity.free_slack --kind $0 --only $1 --seeds $2 > logs/free_slack/$0_$1_s$2.log 2>&1; then echo "done $0 $1 $2" >> logs/free_slack/STATUS.txt; else echo "FAILED $0 $1 $2" >> logs/free_slack/STATUS.txt; fi'
echo "ALL DONE" >> logs/free_slack/STATUS.txt
