"""Train TSFM + PRADA and evaluate on the test split.

    python -m prada.train --task form --model_name moment --seed 0
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .backbones import BACKBONES
from .data.dataset import ECGDataset
from .engine import predict, set_seed
from .metrics import per_class_metrics, summarize
from .models.prada import build_prada
from .tasks import MULTICLASS_TASKS, TASK_CLASS_NAMES, class_names


def build_result(task, model_name, y, prob, weights):
    metrics, aucs, f1s, supports = summarize(task in MULTICLASS_TASKS, y, prob)
    mean_w = weights.mean(axis=0)  # (2, n_classes)
    return {
        "task": task, "method": "prada", "model_name": model_name, **metrics,
        "mean_scale_weights": {"raw": float(mean_w[0].mean()), "beat_aligned": float(mean_w[1].mean())},
        "per_class": [
            {"class": n, "auc": a, "f1": f, "support": s,
             "scale_weights": {"raw": float(mean_w[0][i]), "beat_aligned": float(mean_w[1][i])}}
            for i, (n, a, f, s) in enumerate(zip(class_names(task), aucs, f1s, supports))
        ],
    }


def train(args):
    set_seed(args.seed)
    device = args.device
    train_ds = ECGDataset(args.task, "train", args.data_root, label_ratio=args.label_ratio)
    val_ds = ECGDataset(args.task, "val", args.data_root)
    test_ds = ECGDataset(args.task, "test", args.data_root)
    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=4)
    train_loader, val_loader, test_loader = loader(train_ds, True), loader(val_ds, False), loader(test_ds, False)
    n_classes, n_channels = train_ds.n_classes, train_ds.n_channels
    assert len(class_names(args.task)) == n_classes, "labels do not match prada/tasks.py"

    # condition normalization statistics come from the (subsampled) train split only
    c_mean = torch.tensor(train_ds.rr.mean(axis=0), dtype=torch.float32, device=device)
    c_std = torch.tensor(train_ds.rr.std(axis=0) + 1e-6, dtype=torch.float32, device=device)

    model, lora_params = build_prada(args.model_name, n_classes, n_channels, device, r=args.lora_r)
    lora_init = [p.detach().clone() for p in lora_params]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.Adam([{"params": head_params, "lr": args.head_lr},
                                  {"params": lora_params, "lr": args.lora_lr}])
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler()
    n_head, n_lora = sum(p.numel() for p in head_params), sum(p.numel() for p in lora_params)
    tag = f"{args.model_name}_{args.task}"
    if args.lora_r != 8:
        tag += f"_r{args.lora_r}"
    if args.label_ratio < 1.0:
        tag += f"_ratio{args.label_ratio}"
    tag += f"_seed{args.seed}"
    print(f"[{tag}] train_n={len(train_ds)} trainable: head={n_head:,} lora={n_lora:,}", flush=True)

    trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    best_val, best_state, no_improve = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x1, x2, c, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            c_norm = (c.to(device) - c_mean) / c_std
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, _ = model(x1, x2, c_norm)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * x1.size(0)

        y_val, p_val, _ = predict(model, val_loader, device, c_mean, c_std)
        val_auc = float(np.nanmean(per_class_metrics(y_val, p_val)[0]))
        print(f"[{tag}] epoch {epoch+1}/{args.epochs} loss={total/len(train_ds):.4f} val_auc={val_auc:.4f}", flush=True)
        if val_auc > best_val:
            best_val, no_improve = val_auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_keys}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    # guard: every LoRA tensor must have moved, otherwise the backbone was never adapted
    unchanged = sum(torch.equal(p.detach(), p0) for p, p0 in zip(lora_params, lora_init))
    if unchanged:
        raise RuntimeError(f"{unchanged}/{len(lora_params)} LoRA tensors did not change; results are not valid")

    model.load_state_dict(best_state, strict=False)
    y_test, p_test, weights = predict(model, test_loader, device, c_mean, c_std)

    # buffers are saved as they were for the test pass
    state = dict(best_state)
    state.update({k: v.detach().clone() for k, v in model.named_buffers()})
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, f"prada_{tag}.pt")
    torch.save({"state_dict": state, "task": args.task, "model_name": args.model_name, "seed": args.seed,
                "n_classes": n_classes, "n_channels": n_channels, "c_mean": c_mean.cpu(), "c_std": c_std.cpu(),
                "lora_r": args.lora_r, "lora_alpha": 2 * args.lora_r, "label_ratio": args.label_ratio}, ckpt_path)

    result = build_result(args.task, args.model_name, y_test, p_test, weights)
    result.update(seed=args.seed, label_ratio=args.label_ratio, lora_r=args.lora_r,
                  n_trainable_params=n_head + n_lora, best_val_auc=best_val)
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, f"prada_{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{tag}] test macro_auc={result['macro_auc']:.4f} checkpoint={ckpt_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(TASK_CLASS_NAMES))
    p.add_argument("--model_name", default="moment", choices=BACKBONES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label_ratio", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--lora_lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data_root", default=None, help="default: $PRADA_DATA_ROOT or ./data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    train(p.parse_args())


if __name__ == "__main__":
    main()
