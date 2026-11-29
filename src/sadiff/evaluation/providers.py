"""Score / Jacobian providers used by evaluation and pseudo-target generation.

A provider is a callable ``(u, c, target, alpha, sigma) -> (s, J)`` where
``s`` is the noised conditional score and ``J = d s / d c`` of shape ``(B, N)``.
All providers compute the score under the same frozen parameterisation
``s = -eps / sigma`` so that Teacher / Diffusion / Oracle are directly comparable.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from ..data.oracle import Oracle
from ..models.mdn import MDN, teacher_noised_score
from ..models.score_net import ScoreNet, diffusion_score


class OracleProvider:
    """Ground-truth oracle (synthetic upper bound only)."""

    kind = "oracle"

    def __init__(self, oracle: Oracle):
        self.oracle = oracle

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha, sigma) -> Tuple[Tensor, Tensor]:
        return self.oracle.batch_noised_score_and_jacobian(u, c, target, alpha, sigma)


class TeacherProvider:
    """Frozen MDN teacher: analytic noised score + autodiff Jacobian."""

    kind = "teacher"

    def __init__(self, model: MDN):
        self.model = model.eval()

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha, sigma) -> Tuple[Tensor, Tensor]:
        c_req = c.detach().clone().requires_grad_(True)
        s = teacher_noised_score(self.model, c_req, target, u, alpha, sigma)
        jac = torch.autograd.grad(s.sum(), c_req)[0]
        return s.detach(), jac.detach()


class DiffusionProvider:
    """Trained diffusion model: ``s = -eps_theta / sigma`` + autodiff Jacobian."""

    kind = "diffusion"

    def __init__(self, model: ScoreNet):
        self.model = model.eval()

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha, sigma) -> Tuple[Tensor, Tensor]:
        c_req = c.detach().clone().requires_grad_(True)
        sigma_t = torch.as_tensor(sigma, dtype=u.dtype, device=u.device)
        if sigma_t.dim() == 0:
            sigma_t = sigma_t.expand(u.shape[0])
        s = diffusion_score(self.model, u, sigma_t, c_req, target)
        jac = torch.autograd.grad(s.sum(), c_req)[0]
        return s.detach(), jac.detach()
