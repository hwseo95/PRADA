import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def per_class_metrics(y_true, y_prob, threshold=0.5):
    """Per-class AUROC / F1 / support. Classes with only positives or only negatives get AUC=NaN
    and are skipped by the macro average (np.nanmean)."""
    aucs, f1s, supports = [], [], []
    for c in range(y_true.shape[1]):
        support = int(y_true[:, c].sum())
        supports.append(support)
        aucs.append(float("nan") if support in (0, len(y_true)) else float(roc_auc_score(y_true[:, c], y_prob[:, c])))
        f1s.append(float(f1_score(y_true[:, c], (y_prob[:, c] >= threshold).astype(int), zero_division=0)))
    return aucs, f1s, supports


def summarize(task_is_multiclass, y_true, y_prob):
    """macro AUROC, plus accuracy / macro-F1 by argmax (single-label) or threshold 0.5 (multi-label)."""
    aucs, f1s, supports = per_class_metrics(y_true, y_prob)
    out = {"macro_auc": float(np.nanmean(aucs))}
    if task_is_multiclass:
        t, p = y_true.argmax(axis=1), y_prob.argmax(axis=1)
        out["accuracy"] = float(accuracy_score(t, p))
        out["macro_f1"] = float(f1_score(t, p, average="macro", zero_division=0))
    else:
        pred = (y_prob >= 0.5).astype(int)
        out["accuracy"] = float(accuracy_score(y_true.reshape(-1), pred.reshape(-1)))
        out["macro_f1"] = float(np.mean(f1s))
    return out, aucs, f1s, supports
