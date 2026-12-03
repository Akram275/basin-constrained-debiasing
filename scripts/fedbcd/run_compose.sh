#!/usr/bin/env bash
# Review 7: Fed-BCD composed with FedFB. (A) retrain the FedFB model that Table 2 selects (fb40: 40-round grid, fb340: 340-round grid; same
# alpha, same --rounds so the cosine schedule matches) and save it at the selected round; (B) run the penalty grid of Fed-BCD from it with the
# paper's Phase-2 settings. -> results/fed_acs/<src>_cst<v> (A) and <src>_cmp<v> (B). Analysis: src/report/compose_table.py
cd "$(dirname "$0")/../.."
Q=logs/compose; echo "start $(date)" > $Q/STATUS.txt
try() { for k in 1 2 3; do "$@" && return 0; sleep 180; done; return 1; }
job() { kind=$1; src=$2; v=$3; meth=$4; rnd=$5; R=$6; shift 6; A=${src}_cst$v; B=${src}_cmp$v; mkdir -p results/fed_acs/$A results/fed_acs/$B
  if [ $kind = acs ]; then
    cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$A/
    try env CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds $R --ckpt-every 10 --save-theta-at $rnd --methods $meth --tag $A > $Q/$A.log 2>&1 \
    && cp results/fed_acs/$A/theta_start.pt results/fed_acs/$B/theta_fedavg.pt \
    && try env CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 \
         --methods fedpen:1,fedpen:3,fedpen:10,fedpen:30,fedpen:100,fedpen:300 --tag $B > $Q/$B.log 2>&1 \
    && echo "done $src $v $(date)" >> $Q/STATUS.txt || echo "FAILED $src $v" >> $Q/STATUS.txt
  else
    cp results/fed_acs/$src/adapter_fedavg.pt results/fed_acs/$A/
    try env CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora "$@" --ckpt-every 10 --save-theta-at $rnd --methods $meth --tag $A > $Q/$A.log 2>&1 \
    && cp results/fed_acs/$A/adapter_start.pt results/fed_acs/$B/adapter_fedavg.pt \
    && try env CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora "$@" --lr2 1e-4 --methods fedpen:1,fedpen:10,fedpen:100 --tag $B > $Q/$B.log 2>&1 \
    && echo "done $src $v $(date)" >> $Q/STATUS.txt || echo "FAILED $src $v" >> $Q/STATUS.txt
  fi; }
export -f job try; export Q
# LoRA jobs first (largest memory), then the rest; 4 at a time (GPU0 is shared), up to 3 attempts per step
{ grep "^lora" $Q/jobs.txt; grep "^acs" $Q/jobs.txt | grep fb340; grep "^acs" $Q/jobs.txt | grep "fb40"; } | xargs -P 4 -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date)" >> $Q/STATUS.txt
