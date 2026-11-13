#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs --task pubcov --seed $s --rounds 40 \
  > logs/fed_acs/pubcov_s$s.log 2>&1 && echo "done pubcov_s$s $(date)" >> logs/fed_acs/STATUS.txt || echo "FAILED pubcov_s$s" >> logs/fed_acs/STATUS.txt; done
