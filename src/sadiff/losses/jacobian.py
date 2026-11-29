"""Jacobian-aware loss (M3): L_J = E[w_J(sigma) ||W * (J - J_target)||^2]."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


def jacobian_loss(
    jac_pred: Tensor,
    jac_target: Tensor,
    weight: Optional[Tensor] = None,
    sigma_weight: Optional[Tensor] = None,
) -> Tensor:
    """Mean weighted squared Jacobian error.

    Parameters
    ----------
    jac_pred : (B, D) predicted score Jacobian ``d s / d c``.
    jac_target : (B, D) target Jacobian (typically detached).
    weight : optional (B, D) or (D,) elementwise weights ``W`` (identity when None).
    sigma_weight : optional (B,) per-sample weights ``w_J(sigma)`` (constant 1 when None).
    """
    if jac_pred.shape != jac_target.shape:
        raise ValueError(f"shape mismatch: {tuple(jac_pred.shape)} vs {tuple(jac_target.shape)}")
    err2 = (jac_pred - jac_target.detach()) ** 2
    if weight is not None:
        err2 = err2 * weight
    if sigma_weight is not None:
        err2 = err2 * sigma_weight.view(-1, 1)
    return err2.mean()


def dsm_loss(eps_pred: Tensor, eps: Tensor, weight: Optional[Tensor] = None) -> Tensor:
    """Denoising score matching loss ``w(sigma) ||eps - eps_pred||^2`` (mean over batch)."""
    err2 = (eps_pred - eps) ** 2
    if weight is not None:
        err2 = err2 * weight
    return err2.mean()
