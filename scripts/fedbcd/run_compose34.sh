#!/usr/bin/env bash
# Review 12, W3: composition with FedFB (as scripts/run_compose.sh) for seeds 3-4 of the five frozen-encoder settings, so that
# "Fed-BCD started from FedFB" vs FedFB can be tested over 25 pairs. Starts = the FedFB models that main_table.setting selects for seeds
# 3-4 (fb40 and fb340), listed in logs/compose/jobs34.txt. GPU 1, 5 at a time, 3 attempts per stage. Status logs/compose/STATUS34.txt.
cd "$(dirname "$0")/../.."
Q=logs/compose; S=$Q/STATUS34.txt; echo "start $(date)" > $S
try() { for k in 1 2 3; do "$@" && return 0; sleep 120; done; return 1; }
job() { kind=$1; src=$2; v=$3; meth=$4; rnd=$5; R=$6; shift 6; A=${src}_cst$v; B=${src}_cmp$v; mkdir -p results/fed_acs/$A results/fed_acs/$B
  cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$A/
  try env CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds $R --ckpt-every 10 --save-theta-at $rnd --methods $meth --tag $A > $Q/$A.log 2>&1 \
  && cp results/fed_acs/$A/theta_start.pt results/fed_acs/$B/theta_fedavg.pt \
  && try env CUDA_VISIBLE_DEVICES=1 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 \
       --methods fedpen:1,fedpen:3,fedpen:10,fedpen:30,fedpen:100,fedpen:300 --tag $B > $Q/$B.log 2>&1 \
  && echo "done $src $v $(date)" >> $S || echo "FAILED $src $v" >> $S; }
export -f job try; export Q S
{ grep fb340 $Q/jobs34.txt; grep "fb40 " $Q/jobs34.txt; } | xargs -P 5 -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date)" >> $S
