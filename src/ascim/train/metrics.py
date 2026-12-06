"""Classification metrics and per-layer pre-activation statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

COLLAPSE_STD_FRACTION = 1e-3  # docs/spec.md §5 rule 4: output std < 1e-3 × clip


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Top-1 accuracy."""
    return float((logits.argmax(dim=1) == labels).float().mean())


def confusion_matrix(logits: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    """``[n_classes, n_classes]`` counts; rows = true class, columns = predicted class."""
    index = labels * n_classes + logits.argmax(dim=1)
    return torch.bincount(index, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def per_class_accuracy(confusion: torch.Tensor) -> list[float]:
    """Recall of every class from a confusion matrix."""
    totals = confusion.sum(dim=1).clamp(min=1)
    return (confusion.diag() / totals).tolist()


@torch.no_grad()
def layer_statistics(model: nn.Sequential, inputs: torch.Tensor) -> list[dict[str, Any]]:
    """Pre-activation statistics of every ``Linear`` layer on ``inputs``.

    Per layer: mean, std, 99.9th percentile of |x|, max of |x|, signed min and
    max, and the collapse flag ``std < 1e-3 × max|x|``. The percentile and the
    maximum can initialize the per-layer clip.
    """
    stats: list[dict[str, Any]] = []
    x = inputs
    index = 0
    model.eval()
    for module in model:
        x = module(x)
        if isinstance(module, nn.Linear):
            index += 1
            flat = x.detach().flatten().float().cpu()
            magnitude = flat.abs()
            k = max(1, int(round(0.999 * flat.numel())))
            max_abs = float(magnitude.max())
            std = float(flat.std())
            stats.append({
                "layer": f"L{index}", "n_out": module.out_features,
                "mean": float(flat.mean()), "std": std,
                "p99_9_abs": float(magnitude.kthvalue(k).values), "max_abs": max_abs,
                "min": float(flat.min()), "max": float(flat.max()),
                "collapsed": bool(std < COLLAPSE_STD_FRACTION * max_abs) or max_abs == 0.0,
            })
    return stats


def roc_auc(labels: np.ndarray, scores: np.ndarray, max_fpr: float | None = None) -> float:
    """Area under the ROC curve of ``scores`` (higher = more anomalous) for 0/1 ``labels``.

    Tied scores share one ROC point (trapezoid rule). With ``max_fpr`` the
    result is the partial AUC over FPR in [0, max_fpr], standardized as in
    ``sklearn.metrics.roc_auc_score`` (McClish): 0.5 = chance, 1 = perfect.

    Raises:
        ValueError: if only one class is present or ``max_fpr`` is not in (0, 1].
    """
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc needs both normal and anomalous examples")
    if max_fpr is not None and not 0 < max_fpr <= 1:
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    last = np.r_[np.nonzero(np.diff(sorted_scores))[0], scores.size - 1]  # last of each tie group
    tpr = np.r_[0.0, np.cumsum(sorted_labels)[last] / n_pos]
    fpr = np.r_[0.0, np.cumsum(~sorted_labels)[last] / n_neg]
    if max_fpr is None or max_fpr == 1:
        return float(np.trapezoid(tpr, fpr))
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    end_tpr = np.interp(max_fpr, fpr[stop - 1: stop + 1], tpr[stop - 1: stop + 1])
    partial = float(np.trapezoid(np.r_[tpr[:stop], end_tpr], np.r_[fpr[:stop], max_fpr]))
    low, high = 0.5 * max_fpr ** 2, max_fpr
    return 0.5 * (1.0 + (partial - low) / (high - low))


def auc_per_machine(labels: np.ndarray, scores: np.ndarray, machine_ids: np.ndarray,
                    max_fpr: float) -> dict[int, dict[str, Any]]:
    """AUC and partial AUC per machine ID: ``{id: {"auc", "pauc", "n_normal", "n_anomaly"}}``."""
    labels, scores, machine_ids = map(np.asarray, (labels, scores, machine_ids))
    out: dict[int, dict[str, Any]] = {}
    for machine_id in sorted(set(machine_ids.tolist())):
        pick = machine_ids == machine_id
        out[int(machine_id)] = {
            "auc": roc_auc(labels[pick], scores[pick]),
            "pauc": roc_auc(labels[pick], scores[pick], max_fpr),
            "n_normal": int((labels[pick] == 0).sum()), "n_anomaly": int((labels[pick] == 1).sum()),
        }
    return out
