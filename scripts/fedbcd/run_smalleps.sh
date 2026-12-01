#!/usr/bin/env bash
# Review 2, W1: switching rule at small slack (eps .001, .003 L*), where capacity theory predicts partial removal -> <src>_smalleps
cd "$(dirname "$0")/../.."
Q=logs/smalleps; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
M=fedbcd:0.001,fedbcd:0.003
one() { g=$1; src=$2; shift 2; T=${src}_smalleps; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --rounds2 300 --lr2 0.003 --eval-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
for s in 0 1 2; do
  one 1 income_s$s --task income --seed $s &
  one 1 pubcov_s$s --task pubcov --seed $s &
  one 0 adult_a0.5_s$s --task adult --alpha 0.5 --seed $s &
  one 0 adult_a5_s$s --task adult --alpha 5 --seed $s &
  one 0 celeba_attr_s$s --task celeba --target Attractive --clients 100 --seed $s &
  one 0 bios_surgeon_s$s --task bios --target surgeon --clients 50 --seed $s &
done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
