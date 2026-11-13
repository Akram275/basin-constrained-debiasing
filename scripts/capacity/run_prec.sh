#!/usr/bin/env bash
# Option 2: capacity-guided BCD on 28-class Bios (fairness set = dev half), from saved theta*.
#   nbcd:eps          fixed-length normalised fairness/restore steps (control for pbcd)
#   pbcd:eps:m        same, fairness step preconditioned by mu (G + mu I)^-1, G = top-60 GGN eigenpairs, mu = m * lam_max
#   kbcd:eps:K        Adam BCD on the K blocks with largest blockwise capacity q_b(1e-3)
#   kbcdg:eps:K       Adam BCD on the K blocks with largest |g_b|^2
cd "$(dirname "$0")/../.."
Q=logs/prec; mkdir -p $Q; echo "start $(date)" > $Q/STATUS.txt
V="nbcd:0.1,pbcd:0.1:0.01,pbcd:0.1:0.001,nbcd:0.25,pbcd:0.25:0.01,kbcd:0.1:4,kbcdg:0.1:4"
gpus=(0 1 0)
for s in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=${gpus[$s]} ${PYTHON:-python} -W ignore -m src.capacity.curv --run bios28_erm_s$s --mode pareto \
      --fd-source dev --eval-every 100 --out-sub prec --variants $V > $Q/erm_s$s.log 2>&1 \
    && echo "done erm_s$s $(date)" >> $Q/STATUS.txt || echo "FAILED erm_s$s" >> $Q/STATUS.txt ) &
done
wait; echo "ALL DONE $(date)" >> $Q/STATUS.txt
