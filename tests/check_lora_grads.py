"""Check that lora_A, lora_B1 and lora_B2 all receive gradients, and that they equal the gradients
computed without checkpointing. Runs on CPU. Run it before training on a new environment.

    python -m tests.check_lora_grads --models moment
"""
import argparse
import sys

import torch

from prada.models.prada import build_prada

KEYS = ["lora_A", "lora_B1", "lora_B2"]


def check(name):
    model, params = build_prada(name, 19, 12, "cpu")
    names = {id(p): n for n, p in model.named_parameters()}
    torch.manual_seed(0)
    x1, x2, c = torch.randn(2, 12, 1000), torch.randn(2, 12, 720), torch.randn(2, 2)
    for p in params + list(model.head.parameters()):  # non-zero B so that A gets a gradient too
        p.data.normal_(0, 0.02)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if isinstance(getattr(m, "dropout", None), float):
            m.dropout = 0.0

    def grads(checkpointing):
        stack = getattr(model.backbone, "encoder", None)
        if name == "moment":
            stack.gradient_checkpointing = checkpointing
        model.train()
        for p in params:
            p.grad = None
        torch.manual_seed(123)
        model(x1, x2, c)[0].sum().backward()
        return {names[id(p)]: None if p.grad is None else p.grad.clone() for p in params}

    ref = grads(False)
    got = grads(True)
    ok = True
    for key in KEYS:
        ks = [k for k in ref if k.endswith(key)]
        if any(got[k] is None or ref[k] is None or got[k].abs().sum() == 0 for k in ks):
            print(f"[{name}] {key}: missing or zero gradient -> FAIL")
            ok = False
            continue
        err = max(float((ref[k] - got[k]).abs().max() / (ref[k].abs().max() + 1e-12)) for k in ks)
        print(f"[{name}] {key}: {len(ks)} tensors, max relative error {err:.1e} -> {'OK' if err < 1e-5 else 'FAIL'}")
        ok &= err < 1e-5
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["moment"])
    results = [check(m) for m in ap.parse_args().models]
    sys.exit(0 if all(results) else 1)
