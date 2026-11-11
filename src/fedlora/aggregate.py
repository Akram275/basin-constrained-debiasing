"""LoRA aggregation rules.

All take client adapter states (dicts of A, B, head) and weights w (sum to 1).

  factor_avg  (FedIT):    A = sum w_i A_i,  B = sum w_i B_i
                          -> effective update (sum w B_i)(sum w A_i): has cross terms B_i A_j
  product_avg (exact):    Delta = sum w_i B_i A_i, merged into the base weights,
                          adapters re-initialised (B=0) for the next round
  FFA-LoRA:               A frozen and shared, so factor_avg is already exact.

Head parameters are always averaged (linear layer, FedAvg).
"""
from __future__ import annotations

import torch


def factor_avg(states, w):
    """FedIT-style aggregation: weighted average of every LoRA factor (and head) separately."""
    keys = states[0].keys()
    return {k: sum(wi * st[k] for wi, st in zip(w, states)) for k in keys}


def product_delta(states, w, lora_names, scale):
    """sum_i w_i * scale * B_i A_i for each LoRA module."""
    out = {}
    for n in lora_names:
        out[n] = sum(wi * scale * (st[f"{n}.B"] @ st[f"{n}.A"]) for wi, st in zip(w, states))
    return out


def factor_delta(state, lora_names, scale):
    """Dense LoRA update scale * B @ A of every adapted layer."""
    return {n: scale * state[f"{n}.B"] @ state[f"{n}.A"] for n in lora_names}


def head_avg(states, w):
    """Weighted average of the classification head."""
    return {k: sum(wi * st[k] for wi, st in zip(w, states)) for k in ("head.weight", "head.bias")}


def cross_term_norm(states, w, lora_names, scale):
    """Relative Frobenius gap ||factor_avg delta - product_avg delta|| / ||product_avg delta||."""
    fa = factor_avg(states, w)
    num, den = 0.0, 0.0
    for n in lora_names:
        d_fa = scale * fa[f"{n}.B"] @ fa[f"{n}.A"]
        d_pa = sum(wi * scale * (st[f"{n}.B"] @ st[f"{n}.A"]) for wi, st in zip(w, states))
        num += float(torch.linalg.norm(d_fa - d_pa) ** 2)
        den += float(torch.linalg.norm(d_pa) ** 2)
    return (num / max(den, 1e-30)) ** 0.5
