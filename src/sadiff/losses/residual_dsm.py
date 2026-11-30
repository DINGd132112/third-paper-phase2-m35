"""Residual score-matching loss for method E (MDN Anchor + Residual Diffusion).

Target (unbiased single-sample estimate, M3.5 MATH §3.1):
    r* = -eps/sigma - s_{MDN,sigma}(u; c)
Loss:
    L_res = E || r_theta(u, c, sigma) - r* ||^2
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def _sigma_col(sigma, ref: Tensor) -> Tensor:
    sig = torch.as_tensor(sigma, dtype=ref.dtype, device=ref.device)
    if sig.dim() == 0:
        return sig.expand(ref.shape[0])
    return sig.view(-1)


def residual_target(eps: Tensor, sigma, s_anchor: Tensor) -> Tensor:
    """``r* = -eps/sigma - s_anchor``."""
    return -eps / _sigma_col(sigma, eps) - s_anchor.detach()


def residual_dsm_loss(r_pred: Tensor, eps: Tensor, sigma, s_anchor: Tensor,
                      weight: Optional[Tensor] = None) -> Tensor:
    target = residual_target(eps, sigma, s_anchor)
    err2 = (r_pred - target) ** 2
    if weight is not None:
        err2 = err2 * weight
    return err2.mean()
