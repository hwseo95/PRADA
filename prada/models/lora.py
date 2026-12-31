"""Shared-bottleneck dual-scale LoRA: one down-projection A shared by both scales,
one up-projection per scale (B1: raw signal, B2: beat-aligned signal)."""
import math

import torch
import torch.nn as nn


class DualScaleLoRALinear(nn.Module):
    """Set `active_scale` (1 or 2) before each forward."""

    def __init__(self, base_linear, r=8, alpha=16):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * (1.0 / math.sqrt(r)))
        self.lora_B1 = nn.Parameter(torch.zeros(out_f, r))
        self.lora_B2 = nn.Parameter(torch.zeros(out_f, r))
        self.scale_const = alpha / r
        self.active_scale = 1

    def forward(self, x):
        B = self.lora_B1 if self.active_scale == 1 else self.lora_B2
        return self.base(x) + self.scale_const * (x @ self.lora_A.T @ B.T)

    def lora_params(self):
        return [self.lora_A, self.lora_B1, self.lora_B2]


def set_active_scale(lora_modules, scale_id):
    for m in lora_modules:
        m.active_scale = scale_id


def _wrap(owner, attr, r, alpha, modules, params):
    lora = DualScaleLoRALinear(getattr(owner, attr), r=r, alpha=alpha)
    setattr(owner, attr, lora)
    modules.append(lora)
    params += lora.lora_params()


def apply_lora(backbone, model_name, layer_indices, r=8, alpha=16):
    """Inject LoRA into the attention projections of the selected encoder layers."""
    modules, params = [], []
    for i in layer_indices:
        if model_name == "moment":                # T5Stack: separate q, v
            owner, attrs = backbone.encoder.block[i].layer[0].SelfAttention, ["q", "v"]
        elif model_name == "mantis":              # fused QKV projection
            owner, attrs = backbone.encoder.transformer.layers[i][0].fn, ["to_qkv"]
        else:
            raise ValueError(model_name)
        for attr in attrs:
            _wrap(owner, attr, r, alpha, modules, params)
    return modules, params
