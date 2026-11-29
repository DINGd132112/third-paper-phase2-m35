"""Evaluation metrics shared by M0-M3."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; NaN-safe for constant inputs (returns 0.0)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denom <= 1e-300:
        return 0.0
    return float((a * b).sum() / denom)


def normalized_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    scale = np.sqrt(float((target * target).mean()))
    if scale <= 1e-300:
        return float(np.sqrt(float(((pred - target) ** 2).mean())))
    return float(np.sqrt(float(((pred - target) ** 2).mean())) / scale)


def energy_ratio(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    denom = float((target * target).mean())
    if denom <= 1e-300:
        return float("nan")
    return float((pred * pred).mean() / denom)


def auroc_auprc(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """AUROC / AUPRC for edge detection; ``labels`` binary (1 = true dependency)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    pos = int((labels > 0.5).sum())
    neg = int((labels <= 0.5).sum())
    if pos == 0 or neg == 0:
        return {"auroc": float("nan"), "auprc": float("nan"), "n_pos": pos, "n_neg": neg}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "n_pos": pos,
        "n_neg": neg,
    }


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def band_index(level_index: int, bands: Dict[str, Sequence[int]]) -> str:
    """Map a noise-level index to its named band (low/mid/high)."""
    for name, (lo, hi) in bands.items():
        if int(lo) <= level_index < int(hi):
            return str(name)
    return "other"
