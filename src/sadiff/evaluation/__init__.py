"""Evaluation sub-package: metrics, deterministic inputs, Jacobian/score evaluation."""

from __future__ import annotations

from .evaluate import (
    compute_informative_levels,
    evaluate_jacobians,
    evaluate_teacher_density,
    fixed_conditions,
    fixed_noise,
)
from .metrics import auroc_auprc, band_index, energy_ratio, mean_std, normalized_rmse, pearson
from .providers import DiffusionProvider, OracleProvider, TeacherProvider

__all__ = [
    "pearson",
    "normalized_rmse",
    "energy_ratio",
    "auroc_auprc",
    "mean_std",
    "band_index",
    "compute_informative_levels",
    "evaluate_jacobians",
    "evaluate_teacher_density",
    "fixed_conditions",
    "fixed_noise",
    "OracleProvider",
    "TeacherProvider",
    "DiffusionProvider",
]
