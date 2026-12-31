"""Evaluate a trained PRADA checkpoint on a split.

    python -m prada.evaluate --checkpoint checkpoints/prada_moment_form_seed0.pt
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from .data.dataset import ECGDataset
from .engine import predict
from .models.prada import build_prada
from .train import build_result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default=None, help="default: the task stored in the checkpoint")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data_root", default=None)
    p.add_argument("--output", default=None, help="optional JSON path")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = args.task or ck["task"]
    ds = ECGDataset(task, args.split, args.data_root)
    assert ds.n_classes == ck["n_classes"] and ds.n_channels == ck["n_channels"], "data does not match checkpoint"
    model, _ = build_prada(ck["model_name"], ck["n_classes"], ck["n_channels"], args.device, r=ck["lora_r"],
                           alpha=ck["lora_alpha"])
    trainable = {n for n, q in model.named_parameters() if q.requires_grad}
    missing, unexpected = trainable - set(ck["state_dict"]), model.load_state_dict(ck["state_dict"], strict=False).unexpected_keys
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={sorted(missing)[:5]} unexpected={unexpected[:5]}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    y, prob, weights = predict(model, loader, args.device, ck["c_mean"].to(args.device), ck["c_std"].to(args.device))
    result = build_result(task, ck["model_name"], y, prob, weights)
    print(f"[{ck['model_name']}/{task}/{args.split}] macro_auc={result['macro_auc']:.4f} "
          f"macro_f1={result['macro_f1']:.4f} accuracy={result['accuracy']:.4f}")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
