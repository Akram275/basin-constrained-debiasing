#!/usr/bin/env bash
# W3 sweep, ACS part split into parallel chains on GPU1 (same methods as run_fed_w3.sh); status in logs/fed_w3/STATUS_acs.txt
cd "$(dirname "$0")/../.."
Q=logs/fed_w3; echo "start $(date)" > $Q/STATUS_acs.txt
M=$(grep -E "^M=" scripts/run_fed_w3.sh | head -1 | cut -d= -f2-)
M=$M,$(grep -E "^M=\\\$M," scripts/run_fed_w3.sh | sed -n 1p | cut -d, -f2-),$(grep -E "^M=\\\$M," scripts/run_fed_w3.sh | sed -n 2p | cut -d, -f2-)
echo "$M" >> $Q/STATUS_acs.txt
one() { src=$1; shift; T=${src}_w3; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS_acs.txt || echo "FAILED $T" >> $Q/STATUS_acs.txt; }
( one pubcov_s0 --task pubcov --seed 0; one pubcov_s1 --task pubcov --seed 1 ) &
( one income_s1 --task income --seed 1; one pubcov_s2 --task pubcov --seed 2 ) &
( one income_s2 --task income --seed 2 ) &
wait; echo "ALL DONE $(date)" >> $Q/STATUS_acs.txt
