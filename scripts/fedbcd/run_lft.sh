#!/usr/bin/env bash
# Review 6: Zhou & Goel (2025) local last-layer fine-tuning baseline (src/fedbcd/localft.py) on every frozen-encoder setting -> <src>_lft
cd "$(dirname "$0")/../.."
xargs -P 6 -L 1 bash -c 'src=$1; shift; CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.localft --src $src "$@" > logs/lft/$src.log 2>&1 && echo "done $src" >> logs/lft/STATUS.txt || echo "FAILED $src" >> logs/lft/STATUS.txt' _ < logs/lft/jobs.txt
echo "ALL DONE $(date)" >> logs/lft/STATUS.txt
