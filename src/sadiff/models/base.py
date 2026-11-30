"""Unified score-model interface for M3.5 fusion experiments.

Every model evaluated in M3.5 must expose:

    model.score(u, c, target, sigma) -> s            # (B,)
    model.score_and_jacobian(u, c, target, sigma) -> (s, J)  # J: (B, N)

where ``u = alpha(sigma) * y + sigma * eps`` (frozen M0-M3 VP convention),
``alpha(sigma) = sqrt(1 - sigma^2)`` and the Jacobian is ``d s / d c`` in the
standardised condition space (identical definition for all model types).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Tuple, Union

import torch
from torch import Tensor

ScalarOrTensor = Union[float, Tensor]


def alpha_of_sigma(sigma: ScalarOrTensor) -> Tensor:
    """VP signal coefficient ``alpha(sigma) = sqrt(1 - sigma^2)``."""
    sigma_t = torch.as_tensor(sigma)
    return torch.sqrt(torch.clamp(1.0 - sigma_t * sigma_t, min=0.0))


def sigma_vector(sigma: ScalarOrTensor, ref: Tensor) -> Tensor:
    """Broadcast ``sigma`` to shape ``(B,)`` on ``ref``'s device/dtype."""
    sig = torch.as_tensor(sigma, dtype=ref.dtype, device=ref.device)
    if sig.dim() == 0:
        return sig.expand(ref.shape[0])
    return sig.view(-1)


class ScoreModel(ABC, torch.nn.Module):
    """Base class with the unified M3.5 interface."""

    @abstractmethod
    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma: ScalarOrTensor) -> Tensor:
        raise NotImplementedError

    def score_and_jacobian(
        self, u: Tensor, c: Tensor, target: Tensor, sigma: ScalarOrTensor
    ) -> Tuple[Tensor, Tensor]:
        """Return ``(s, J)`` with ``J = d s / d c`` (autodiff, exact for all models)."""
        c_req = c.detach().clone().requires_grad_(True)
        s = self.score(u, c_req, target, sigma)
        jac = torch.autograd.grad(s.sum(), c_req)[0]
        return s.detach(), jac.detach()
