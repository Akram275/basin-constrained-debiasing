#!/usr/bin/env bash
# Review 2, W4: baselines with the same checkpoint selection as Fed-BCD (metrics logged every 10 rounds) and the local penalty on the same
# 6-value lambda grid as the penalty rule -> results/fed_acs/<src>_bckA (local penalty, FairFed) and <src>_bckB (FairFed+RW, FedFB);
# Bios-LoRA -> lora_bios_s<s>_bck. Same FL training as the paper's baselines (40 rounds, theta* copied, so FedAvg is not retrained).
cd "$(dirname "$0")/../.."
Q=logs/bck; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
MA=locreg:1,locreg:3,locreg:10,locreg:30,locreg:100,locreg:300,fairfed:0.1,fairfed:0.5,fairfed:1
MB=fairfedrw:0.5,fairfedrw:1,fedfb:0.0003,fedfb:0.001,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
ML=fairfed:0.1,fairfed:1,fairfedrw:1,locreg:1,locreg:10,locreg:100,fedfb:0.003,fedfb:0.01,fedfb:0.03,fedfb:0.1
one() { g=$1; src=$2; k=$3; M=$4; shift 4; T=${src}_bck$k; mkdir -p results/fed_acs/$T; cp results/fed_acs/$src/theta_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_acs "$@" --rounds 40 --ckpt-every 10 --methods $M --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
lora() { g=$1; s=$2; T=lora_bios_s${s}_bck; mkdir -p results/fed_acs/$T; cp results/fed_acs/lora_bios_s$s/adapter_fedavg.pt results/fed_acs/$T/
  CUDA_VISIBLE_DEVICES=$g ${PYTHON:-python} -W ignore -m src.fedbcd.fed_lora --seed $s --ckpt-every 10 --methods $ML --tag $T \
    > $Q/$T.log 2>&1 && echo "done $T $(date)" >> $Q/STATUS.txt || echo "FAILED $T" >> $Q/STATUS.txt; }
for s in 0 1 2; do
  for k in A B; do M=$([ $k = A ] && echo $MA || echo $MB)
    one 1 income_s$s $k $M --task income --seed $s &
    one 1 pubcov_s$s $k $M --task pubcov --seed $s &
  done
  one 0 adult_a0.5_s$s A $MA,$MB --task adult --alpha 0.5 --seed $s &
  one 0 adult_a5_s$s A $MA,$MB --task adult --alpha 5 --seed $s &
  one 0 celeba_attr_s$s A $MA,$MB --task celeba --target Attractive --clients 100 --seed $s &
  one 0 bios_surgeon_s$s A $MA,$MB --task bios --target surgeon --clients 50 --seed $s &
  lora 1 $s &
done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
