"""Minimal hand-written LoRA so aggregation of A/B factors is fully explicit.

W x + scale * B A x, with A: (r, d_in), B: (d_out, r). B = 0 at init.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update scale * B @ A."""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def reset(self, gen: torch.Generator):
        # kaiming-uniform like peft, from an explicit generator so all clients share A
        """Kaiming-uniform A from an explicit generator (shared by all clients), zero B."""
        bound = 1.0 / math.sqrt(self.A.shape[1])
        with torch.no_grad():
            a = torch.rand(self.A.shape, generator=gen) * 2 * bound - bound
            self.A.copy_(a.to(self.A.device))
            self.B.zero_()

    def delta(self) -> torch.Tensor:
        """Dense update scale * B @ A."""
        return self.scale * self.B @ self.A

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.t()) @ self.B.t())


def inject_lora(model: nn.Module, targets=("query", "value"), r=8, alpha=16.0):
    """Replace target nn.Linear modules by LoRALinear. Returns {name: LoRALinear}."""
    found = {}
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r, alpha)
                setattr(mod, child_name, lora)
                found[f"{name}.{child_name}"] = lora
    return found
