"""Denoising score-matching loss (M2): ``L = E[w(sigma) ||eps - eps_theta||^2]``."""

from __future__ import annotations

from typing import Optional

from torch import Tensor


def dsm_loss(eps_pred: Tensor, eps: Tensor, weight: Optional[Tensor] = None) -> Tensor:
    """Mean weighted squared noise-prediction error (``w(sigma) == 1`` in this phase)."""
    err2 = (eps_pred - eps) ** 2
    if weight is not None:
        err2 = err2 * weight
    return err2.mean()
