#!/usr/bin/env bash
# Review 11, W4: seeds 3 and 4 on the five frozen-encoder settings, for the paired tests of the penalty rule against FedFB, the local
# penalty and the post-hoc local penalty (25 pairs instead of 15-18). Bios-LoRA not run (cost).
# Stage A: Phase 1 (FedAvg, same args as seeds 0-2) -> results/fed_acs/<p>_s<s>/ (+ one cheap fedhardt run).
# Stage B: penalty rule, one lambda per job -> <p>_s<s>_pen_<lam> (read by fed_report.with_w3); FedFB / local-penalty grids with
#          checkpoints every 10 rounds -> <p>_s<s>_bckB / _bckA (as scripts/run_bck.sh); post-hoc local penalty -> <p>_s<s>_ft_ftloc_<lam>.
cd "$(dirname "$0")/../.."
Q=logs/seeds34; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
run() { T=$1; shift; for k in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --tag $T > $Q/$T.log 2>&1 && grep -q "\] done" $Q/$T.log \
      && { echo "done $T $(date)" >> $Q/STATUS.txt; return 0; }
    rm -f results/fed_acs/$T/log.jsonl; sleep 120; done; echo "FAILED $T" >> $Q/STATUS.txt; }
jobA() { src=$1; shift; run $src "$@" --rounds 40 --methods fedhardt:0.01; }
jobB() { src=$1; kind=$2; par=$3; shift 3
  case $kind in
    pen) T=${src}_pen_$par; M="fedpen:$par"; X="--rounds2 300 --lr2 0.003 --eval-every 10" ;;
    ft)  T=${src}_ft_ftloc_$par; M="ftloc:$par"; X="--rounds2 300" ;;
    bckA) T=${src}_bckA; M=locreg:1,locreg:3,locreg:10,locreg:30,locreg:100,locreg:300; X="--ckpt-every 10" ;;
    bckB) T=${src}_bckB; M=fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1; X="--ckpt-every 10" ;;
  esac
  mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  run $T "$@" --rounds 40 $X --methods $M; }
export -f run jobA jobB; export Q
SETS=("celeba_attr|--task celeba --target Attractive --clients 100" "bios_surgeon|--task bios --target surgeon --clients 50"
      "income|--task income" "pubcov|--task pubcov" "adult_a0.5|--task adult --alpha 0.5")
for set in "${SETS[@]}"; do n=${set%%|*}; a=${set#*|}; for s in 3 4; do echo "${n}_s$s $a --seed $s"; done; done > $Q/jobsA.txt
xargs -P 10 -L 1 bash -c 'jobA "$@"' _ < $Q/jobsA.txt
echo "stage A done $(date)" >> $Q/STATUS.txt
{ for set in "${SETS[@]}"; do n=${set%%|*}; a=${set#*|}; for s in 3 4; do
    for l in 1 3 10 30 100 300; do echo "${n}_s$s pen $l $a --seed $s"; echo "${n}_s$s ft $l $a --seed $s"; done
    echo "${n}_s$s bckA 0 $a --seed $s"; echo "${n}_s$s bckB 0 $a --seed $s"; done; done; } > $Q/jobsB.txt
xargs -P 10 -L 1 bash -c 'jobB "$@"' _ < $Q/jobsB.txt
echo "ALL DONE $(date)" >> $Q/STATUS.txt
