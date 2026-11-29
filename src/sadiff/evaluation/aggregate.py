"""Aggregation helpers for multi-seed experiment summaries (M1-M3)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


def mean_std(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std}


def summarize_rows(rows: Sequence[Mapping[str, Any]], metrics: Sequence[str],
                   group_by: str = "family") -> Dict[str, Dict[str, Dict[str, float]]]:
    """Group experiment rows and return mean/std per group and per metric."""
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[group_by]), []).append(row)
    return {
        group: {metric: mean_std(row[metric] for row in group_rows) for metric in metrics}
        for group, group_rows in groups.items()
    }


def macro_average(per_group: Mapping[str, Mapping[str, Mapping[str, float]]],
                  groups: Sequence[str], metric: str) -> Dict[str, float]:
    """Macro-average the per-group means of one metric (equal weight per group)."""
    means = [per_group[group][metric]["mean"] for group in groups if group in per_group]
    clean = [value for value in means if np.isfinite(value)]
    if not clean:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(clean)), "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0}


def pearson_gain_ratio(arm_value: float, a_value: float, b_value: float) -> float:
    """``(arm - A) / (B - A)``; NaN when the oracle-gain denominator is not positive."""
    denominator = float(b_value) - float(a_value)
    if not np.isfinite(denominator) or denominator <= 0:
        return float("nan")
    return (float(arm_value) - float(a_value)) / denominator
