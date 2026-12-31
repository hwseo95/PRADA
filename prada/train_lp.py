"""TSFM alone: linear probe on the frozen encoder (raw signal only), the baseline for PRADA.

    python -m prada.train_lp --task form --model_name moment --seed 0

moment uses the model's own classification head; mantis a linear layer on the pooled feature.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .backbones import BACKBONES, load_backbone
from .data.dataset import ECGDataset
from .engine import set_seed
from .metrics import summarize
from .tasks import MULTICLASS_TASKS, TASK_CLASS_NAMES


class LinearProbe(nn.Module):
    def __init__(self, backbone, feat_dim, n_classes):
        super().__init__()
        self.backbone = backbone
        for p in backbone.parameters():
            p.requires_grad = False
        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        with torch.no_grad():
            feat = self.backbone.extract_features(x)
        return self.classifier(feat)


@torch.no_grad()
def predict(model, forward, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(forward(x.to(device))).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(TASK_CLASS_NAMES))
    p.add_argument("--model_name", default="moment", choices=BACKBONES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label_ratio", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seq_len", type=int, default=1000, help="raw samples used (longer records are cropped)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data_root", default=None)
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()

    set_seed(args.seed)
    ds = {s: ECGDataset(args.task, s, args.data_root, dual=False, seq_len=args.seq_len,
                        label_ratio=args.label_ratio) for s in ["train", "val", "test"]}
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=s == "train", num_workers=4)
               for s, d in ds.items()}
    n_classes, n_channels = ds["train"].n_classes, ds["train"].n_channels

    backbone, feat_dim = load_backbone(args.model_name, n_classes, n_channels, args.device)
    if args.model_name == "moment":
        model = backbone.to(args.device)
        forward = lambda x: model.classify(x_enc=x).logits
    else:
        model = LinearProbe(backbone, feat_dim, n_classes).to(args.device)
        forward = model
    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    tag = f"{args.model_name}_{args.task}" + (f"_ratio{args.label_ratio}" if args.label_ratio < 1 else "") + f"_seed{args.seed}"
    multiclass = args.task in MULTICLASS_TASKS

    best_val, best_state, no_improve = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(args.device), y.to(args.device)
            optimizer.zero_grad()
            loss = criterion(forward(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
        val_auc = summarize(multiclass, *predict(model, forward, loaders["val"], args.device))[0]["macro_auc"]
        print(f"[lp {tag}] epoch {epoch+1}/{args.epochs} loss={total/len(ds['train']):.4f} val_auc={val_auc:.4f}", flush=True)
        if val_auc > best_val:
            best_val, no_improve = val_auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    model.load_state_dict(best_state)
    metrics = summarize(multiclass, *predict(model, forward, loaders["test"], args.device))[0]
    result = {"task": args.task, "method": "linear_probe", "model_name": args.model_name, "seed": args.seed,
              "label_ratio": args.label_ratio, **metrics,
              "n_trainable_params": sum(q.numel() for q in params)}
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, f"lp_{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[lp {tag}] test macro_auc={metrics['macro_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
