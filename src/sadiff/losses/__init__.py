"""Losses sub-package: NLL, DSM, Jacobian-aware, and M3.5 fusion losses."""

from __future__ import annotations

from .distillation import distillation_loss, dsm_plus_distillation
from .dsm import dsm_loss
from .hybrid_objective import anchor_plus_residual, hybrid_dsm_loss
from .jacobian import jacobian_loss
from .nll import mixture_nll_loss
from .residual_dsm import residual_dsm_loss, residual_target

__all__ = [
    "mixture_nll_loss",
    "dsm_loss",
    "jacobian_loss",
    "residual_dsm_loss",
    "residual_target",
    "hybrid_dsm_loss",
    "anchor_plus_residual",
    "distillation_loss",
    "dsm_plus_distillation",
]
