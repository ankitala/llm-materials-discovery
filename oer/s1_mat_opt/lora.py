import math
from contextlib import contextmanager

import torch
from torch import nn

from ..backbone import last_blocks


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.active = True

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        output = self.base(x)
        if not self.active:
            return output
        delta = self.up(self.down(self.dropout(x.to(self.down.weight.dtype))))
        return output + (delta * self.scale).to(output.dtype)


def attach(model, count=4, rank=8, alpha=16, dropout=0.05):
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError("Adapters already attached")
    paths = []
    for block in last_blocks(model, count):
        found = []
        for path, module in block.named_modules():
            parent, _, name = path.rpartition(".")
            if name in targets and isinstance(module, nn.Linear):
                found.append(name)
                paths.append((block.get_submodule(parent), name, module))
        if sorted(found) != sorted(targets):
            raise ValueError("Unexpected attention or feed-forward projections")
    model.requires_grad_(False).eval()
    for parent, name, module in paths:
        setattr(parent, name, LoRALinear(module, rank, alpha, dropout))
    return model


@contextmanager
def reference(model):
    adapters = [m for m in model.modules() if isinstance(m, LoRALinear)]
    if not adapters:
        raise ValueError("No adapters")
    flags = [(m, m.active) for m in adapters]
    try:
        for layer, _ in flags:
            layer.active = False
        with torch.no_grad():
            yield model
    finally:
        for layer, active in flags:
            layer.active = active
