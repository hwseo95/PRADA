"""Helpers shared by training and evaluation."""
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, c_mean, c_std):
    model.eval()
    probs, labels, weights = [], [], []
    for x1, x2, c, y in loader:
        c_norm = (c.to(device) - c_mean) / c_std
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits, w = model(x1.to(device), x2.to(device), c_norm)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
        weights.append(w.detach().float().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs), np.concatenate(weights)
