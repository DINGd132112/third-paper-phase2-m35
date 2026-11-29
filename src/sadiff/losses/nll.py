"""Negative log-likelihood losses (Gaussian-mixture conditional density)."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def mixture_nll_loss(
    log_pi: Tensor, mu: Tensor, log_scale: Tensor, y: Tensor, return_log_prob: bool = False
) -> Tensor:
    """Mean NLL of ``y`` under ``sum_k pi_k N(mu_k, scale_k^2)`` (or log-prob per sample).

    Parameters
    ----------
    log_pi : (B, K) log component weights (normalised).
    mu, log_scale : (B, K) component locations and log scales.
    y : (B,) targets.
    return_log_prob : return per-sample log density instead of the mean NLL.
    """
    d = y.view(-1, 1) - mu
    log_n = -0.5 * (d * d / torch.exp(2.0 * log_scale) + 2.0 * log_scale + float(np.log(2.0 * np.pi)))
    log_prob = torch.logsumexp(log_pi + log_n, dim=-1)
    if return_log_prob:
        return log_prob
    return -log_prob.mean()
