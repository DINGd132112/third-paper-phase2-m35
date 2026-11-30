"""Hybrid score objectives (M3.5 method E / A2).

- ``hybrid_dsm_loss``: DSM on the full hybrid score ``s_hybrid = s_MDN + r`` used for
  A2 joint fine-tuning: ``E || s_hybrid + eps/sigma ||^2``.
- ``anchor_plus_residual``: convenience constructor of the hybrid score.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _sigma_col(sigma, ref: Tensor) -> Tensor:
    sig = torch.as_tensor(sigma, dtype=ref.dtype, device=ref.device)
    if sig.dim() == 0:
        return sig.expand(ref.shape[0])
    return sig.view(-1)


def hybrid_dsm_loss(s_hybrid: Tensor, eps: Tensor, sigma, weight=None) -> Tensor:
    """DSM loss on a complete score field: ``E ||s + eps/sigma||^2`` (M3 convention)."""
    residual = s_hybrid + eps / _sigma_col(sigma, eps)
    err2 = residual ** 2
    if weight is not None:
        err2 = err2 * weight
    return err2.mean()


def anchor_plus_residual(s_anchor: Tensor, r_pred: Tensor) -> Tensor:
    return s_anchor + r_pred
