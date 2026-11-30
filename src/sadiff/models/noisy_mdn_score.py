"""Noisy MDN score model (M3.5): analytic ``s_{MDN,sigma}`` with autodiff Jacobian.

Reuses the frozen M1/M3 mixture teacher machinery (``models/mdn.py``):
``s_{MDN,sigma} = d/du log sum_k pi_k N(u; alpha mu_k, alpha^2 scale_k^2 + sigma^2)``.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from .base import ScoreModel, alpha_of_sigma
from .mdn import MDN, teacher_noised_params, teacher_noised_score


def noisy_mdn_score(mdn: MDN, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
    alpha = alpha_of_sigma(sigma)
    return teacher_noised_score(mdn, c, target, u, alpha, sigma)


def noisy_mdn_score_and_jacobian(
    mdn: MDN, u: Tensor, c: Tensor, target: Tensor, sigma
) -> Tuple[Tensor, Tensor]:
    c_req = c.detach().clone().requires_grad_(True)
    s = noisy_mdn_score(mdn, u, c_req, target, sigma)
    jac = torch.autograd.grad(s.sum(), c_req)[0]
    return s.detach(), jac.detach()


class NoisyMDNScore(ScoreModel):
    """Frozen MDN used as a score model (Anchor / Teacher role)."""

    def __init__(self, mdn: MDN, freeze: bool = True):
        super().__init__()
        self.mdn = mdn
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.mdn.eval()
        for parameter in self.mdn.parameters():
            parameter.requires_grad_(False)

    def unfreeze(self) -> None:
        for parameter in self.mdn.parameters():
            parameter.requires_grad_(True)

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        return noisy_mdn_score(self.mdn, u, c, target, sigma)

    def score_and_jacobian(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tuple[Tensor, Tensor]:
        return noisy_mdn_score_and_jacobian(self.mdn, u, c, target, sigma)
