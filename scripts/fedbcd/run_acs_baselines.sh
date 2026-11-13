#!/usr/bin/env bash
# Hardt + Agarwal (+ penalty lam 30-300) on the 5 ACSIncome seeds; then ACSEmployment: full src.fedbcd.acs run + the same baselines.
cd "$(dirname "$0")/../.."
Q=logs/acs_bl; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
inc() { for s in "$@"; do CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.acs_baselines --run race_bw_h32x32_wd0.001_s$s \
          --joint 30,100,300 > $Q/inc_s$s.log 2>&1 && echo "done inc_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED inc_s$s" >> $Q/STATUS.txt; done; }
emp() { for s in "$@"; do
          CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.acs --task employment --wd 1e-3 --seed $s > $Q/emp_s$s.log 2>&1 \
            || { echo "FAILED emp_s$s" >> $Q/STATUS.txt; continue; }
          CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} -W ignore -m src.fedbcd.acs_baselines --run emp_race_bw_h32x32_wd0.001_s$s \
            > $Q/emp_bl_s$s.log 2>&1 && echo "done emp_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED emp_bl_s$s" >> $Q/STATUS.txt; done; }
( GPU=0 inc 0 1 2 3 4 ) &
( GPU=1 emp 0 1 2 ) &
wait
( GPU=0 emp 3 ) & ( GPU=1 emp 4 ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
