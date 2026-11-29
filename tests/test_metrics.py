"""Metric helper tests."""

from __future__ import annotations

import numpy as np
import pytest

from sadiff.evaluation.metrics import (
    auroc_auprc,
    band_index,
    energy_ratio,
    mean_std,
    normalized_rmse,
    pearson,
)


def test_pearson() -> None:
    x = np.arange(10.0)
    assert abs(pearson(x, 2 * x + 1) - 1.0) < 1e-12
    assert abs(pearson(x, -x) + 1.0) < 1e-12
    assert pearson(x, np.ones_like(x)) == 0.0


def test_normalized_rmse_and_energy() -> None:
    target = np.array([1.0, 2.0, 3.0])
    assert abs(normalized_rmse(target, target)) < 1e-14
    assert abs(normalized_rmse(target / 2, target) - 0.5) < 1e-12
    assert abs(energy_ratio(2 * target, target) - 4.0) < 1e-12


def test_auroc_perfect_and_degenerate() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    result = auroc_auprc(scores, labels)
    assert result["auroc"] == 1.0
    assert result["auprc"] == 1.0
    degenerate = auroc_auprc(scores, np.zeros(4))
    assert np.isnan(degenerate["auroc"])


def test_mean_std_and_band() -> None:
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert abs(mean - 2.0) < 1e-12
    assert abs(std - 1.0) < 1e-12
    bands = {"low": [0, 7], "mid": [7, 14], "high": [14, 20]}
    assert band_index(0, bands) == "low"
    assert band_index(7, bands) == "mid"
    assert band_index(19, bands) == "high"
