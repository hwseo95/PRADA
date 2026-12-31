"""PRADA model: frozen TSFM encoder + dual-scale LoRA + rhythm-conditioned gate.

The condition vector c = [CV(RR), mean heart rate] is computed from R-peaks only. It drives a small
gate MLP that adjusts the per-class mixing weights of the two scale-specific classifiers."""
import torch
import torch.nn as nn

from ..backbones import extract_features, load_backbone
from .lora import apply_lora, set_active_scale


# --- reentrant gradient checkpointing + scale-switching LoRA --------------------------------------------------
# MOMENT (HF T5Stack) re-runs each block's forward during backward. By then `active_scale` holds the
# value of the *last* forward (2), so the scale-1 recomputation would silently use B2 and B1 would never get a
# gradient. We remember the scale at forward time and restore it during recomputation.
def _wrap_with_scale(orig, scaled):
    def scale_aware_checkpoint(fn, *args, **kwargs):
        scale = scaled[0].active_scale

        def wrapped(*a, **k):
            prev = scaled[0].active_scale
            for m in scaled:
                m.active_scale = scale
            try:
                return fn(*a, **k)
            finally:
                for m in scaled:
                    m.active_scale = prev

        return orig(wrapped, *args, **kwargs)

    scale_aware_checkpoint._scale_aware = True
    return scale_aware_checkpoint


_SCALE_CKPT_MODULES = []  # LoRA modules of the current model (transformers < 4.35 path)


def _register_scale_ckpt(backbone, lora_modules):
    """Supports both checkpointing implementations; raises instead of silently doing nothing."""
    stacks = [m for m in backbone.modules()
              if type(m).__name__ == "T5Stack" and getattr(m, "gradient_checkpointing", False)]
    n_wrapped = 0
    for mod in backbone.modules():  # transformers >= 4.35: instance attribute
        orig = getattr(mod, "_gradient_checkpointing_func", None)
        if orig is None:
            continue
        if not getattr(orig, "_scale_aware", False):
            mod._gradient_checkpointing_func = _wrap_with_scale(orig, lora_modules)
        n_wrapped += 1
    need_global = [m for m in stacks if getattr(m, "_gradient_checkpointing_func", None) is None]
    if need_global:  # transformers < 4.35: module-level `checkpoint`
        import transformers.models.t5.modeling_t5 as t5mod

        _SCALE_CKPT_MODULES[:] = lora_modules
        if not getattr(t5mod.checkpoint, "_scale_aware", False):
            orig_global = t5mod.checkpoint

            def global_wrapper(fn, *args, **kwargs):
                if not _SCALE_CKPT_MODULES:
                    return orig_global(fn, *args, **kwargs)
                return _wrap_with_scale(orig_global, _SCALE_CKPT_MODULES)(fn, *args, **kwargs)

            global_wrapper._scale_aware = True
            t5mod.checkpoint = global_wrapper
        n_wrapped += len(need_global)
    if stacks and n_wrapped == 0:
        raise RuntimeError("Could not install the scale-aware checkpoint wrapper; scale-1 LoRA would not train. "
                           "Check the transformers version.")


class GateMLP(nn.Module):
    """c (B, 2) -> delta of the mixing logits (B, 2, n_classes). Last layer is zero-initialized."""

    def __init__(self, n_classes, n_scales=2, hidden=16):
        super().__init__()
        self.n_scales, self.n_classes = n_scales, n_classes
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, n_scales * n_classes))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, c):
        return self.net(c).view(-1, self.n_scales, self.n_classes)


class GatedHead(nn.Module):
    def __init__(self, feat_dim, n_classes, n_scales=2, gate_hidden=16):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(feat_dim, n_classes) for _ in range(n_scales)])
        self.combine_logits_base = nn.Parameter(torch.zeros(n_scales, n_classes))
        self.gate = GateMLP(n_classes, n_scales, hidden=gate_hidden)

    def forward(self, feats, c):
        scale_logits = torch.stack([lin(f) for lin, f in zip(self.linears, feats)], dim=1)  # (B, 2, n_classes)
        weights = torch.softmax(self.combine_logits_base.unsqueeze(0) + self.gate(c), dim=1)
        return (scale_logits * weights).sum(dim=1), weights


class PRADA(nn.Module):
    def __init__(self, backbone, model_name, lora_modules, n_classes, feat_dim, gate_hidden=16):
        super().__init__()
        self.backbone = backbone
        self.model_name = model_name
        self.lora_modules = lora_modules
        _register_scale_ckpt(backbone, lora_modules)
        self.head = GatedHead(feat_dim, n_classes, gate_hidden=gate_hidden)
        for p in backbone.head.parameters():  # the backbone's own head is unused
            p.requires_grad = False

    def _extract(self, x):
        # reentrant checkpointing only propagates gradients if the input requires grad
        if self.model_name == "moment" and self.training and not x.requires_grad:
            x = x.detach().requires_grad_(True)
        return extract_features(self.backbone, x)

    def forward(self, x1, x2, c):
        """x1: raw (B, C, T1), x2: beat-aligned (B, C, T2), c: normalized condition (B, 2)."""
        set_active_scale(self.lora_modules, 1)
        feat1 = self._extract(x1)
        set_active_scale(self.lora_modules, 2)
        feat2 = self._extract(x2)
        return self.head([feat1, feat2], c)


def build_prada(model_name, n_classes, n_channels, device, r=8, alpha=None, gate_hidden=16):
    """Returns (model, lora_parameters)."""
    backbone, feat_dim = load_backbone(model_name, n_classes, n_channels, device)
    for p in backbone.parameters():
        p.requires_grad = False
    if model_name == "mantis":
        layers = range(min(12, len(backbone.encoder.transformer.layers)))
    else:
        layers = range(12)
    lora_modules, lora_params = apply_lora(backbone, model_name, list(layers), r=r, alpha=alpha or 2 * r)
    model = PRADA(backbone, model_name, lora_modules, n_classes, feat_dim, gate_hidden=gate_hidden).to(device)
    return model, lora_params
