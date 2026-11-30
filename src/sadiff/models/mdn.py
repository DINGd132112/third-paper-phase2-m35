"""Mixture Density Network teacher (M1) and its noised-score / Jacobian routines.

Teacher in standardised space::

    p_T(y | c) = sum_k pi_k(c) N(y; mu_k(c), scale_k(c)^2)

Noised teacher distribution (Gaussian convolution, closed form)::

    p_{T,sigma}(u | c) = sum_k pi_k N(u; alpha mu_k, alpha^2 scale_k^2 + sigma^2)

Score parameterisation is the frozen one: ``s = -eps / sigma``; the noised score is
available in closed form and its Jacobian wrt the condition is obtained by
automatic differentiation.
"""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..losses.nll import mixture_nll_loss

ScalarOrTensor = Union[float, Tensor]


def _col(value: ScalarOrTensor, ref: Tensor) -> Tensor:
    if isinstance(value, (int, float)):
        value = torch.as_tensor(float(value), dtype=ref.dtype, device=ref.device)
    value = value.to(device=ref.device, dtype=ref.dtype)
    if value.dim() == 0:
        return value.view(1).expand(ref.shape[0]).view(-1, 1)
    if value.dim() == 1:
        return value.view(-1, 1)
    return value


def _activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation: {name!r}")


class MDN(nn.Module):
    """Mixture density network mapping ``(condition, target node) -> mixture params``."""

    def __init__(
        self,
        n_nodes: int,
        n_components: int = 4,
        hidden: Sequence[int] = (128, 128),
        activation: str = "silu",
        log_scale_min: float = -8.0,
        log_scale_max: float = 3.0,
    ):
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.n_components = int(n_components)
        self.log_scale_min = float(log_scale_min)
        self.log_scale_max = float(log_scale_max)

        in_dim = self.n_nodes + self.n_nodes          # condition + target one-hot
        layers: list[nn.Module] = []
        last = in_dim
        for width in hidden:
            layers += [nn.Linear(last, int(width)), _activation(activation)]
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head_logits = nn.Linear(last, self.n_components)
        self.head_mu = nn.Linear(last, self.n_components)
        self.head_log_scale = nn.Linear(last, self.n_components)

    def forward(self, c: Tensor, target: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(log_pi, mu, log_scale)`` each of shape ``(B, K)``."""
        onehot = F.one_hot(target.long(), self.n_nodes).to(dtype=c.dtype)
        h = self.trunk(torch.cat([c, onehot], dim=-1))
        log_pi = F.log_softmax(self.head_logits(h), dim=-1)
        mu = self.head_mu(h)
        log_scale = torch.clamp(self.head_log_scale(h), self.log_scale_min, self.log_scale_max)
        return log_pi, mu, log_scale

    @classmethod
    def from_config(cls, cfg: Mapping) -> "MDN":
        teacher = cfg["teacher"]
        return cls(
            n_nodes=int(cfg["data"]["n_nodes"]),
            n_components=int(teacher["n_components"]),
            hidden=tuple(int(v) for v in teacher["hidden"]),
            activation=str(teacher.get("activation", "silu")),
            log_scale_min=float(teacher["log_scale_min"]),
            log_scale_max=float(teacher["log_scale_max"]),
        )


# ---------------------------------------------------------------------------
# conditional density / NLL
# ---------------------------------------------------------------------------
def teacher_log_prob(
    model: MDN, c: Tensor, target: Tensor, y: Tensor
) -> Tensor:
    log_pi, mu, log_scale = model(c, target)
    return mixture_nll_loss(log_pi, mu, log_scale, y, return_log_prob=True)


def teacher_nll(model: MDN, c: Tensor, target: Tensor, y: Tensor) -> Tensor:
    log_pi, mu, log_scale = model(c, target)
    return mixture_nll_loss(log_pi, mu, log_scale, y)


# ---------------------------------------------------------------------------
# noised density / score / Jacobian
# ---------------------------------------------------------------------------
def teacher_noised_params(
    model: MDN, c: Tensor, target: Tensor, alpha: ScalarOrTensor, sigma: ScalarOrTensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Noised mixture parameters ``(log_pi, mu_noised, var_noised)`` of shape (B,K)."""
    log_pi, mu, log_scale = model(c, target)
    alpha_c = _col(alpha, c)
    sigma_c = _col(sigma, c)
    mu_n = alpha_c * mu
    var_n = alpha_c ** 2 * torch.exp(2.0 * log_scale) + sigma_c ** 2
    return log_pi, mu_n, var_n


def teacher_noised_log_prob(
    model: MDN, c: Tensor, target: Tensor, u: Tensor, alpha: ScalarOrTensor, sigma: ScalarOrTensor
) -> Tensor:
    log_pi, mu_n, var_n = teacher_noised_params(model, c, target, alpha, sigma)
    d = u.view(-1, 1) - mu_n
    log_n = -0.5 * (d * d / var_n + torch.log(var_n) + float(np.log(2.0 * np.pi)))
    return torch.logsumexp(log_pi + log_n, dim=-1)


def teacher_noised_score(
    model: MDN, c: Tensor, target: Tensor, u: Tensor, alpha: ScalarOrTensor, sigma: ScalarOrTensor
) -> Tensor:
    log_pi, mu_n, var_n = teacher_noised_params(model, c, target, alpha, sigma)
    d = u.view(-1, 1) - mu_n
    weights = torch.softmax(log_pi - 0.5 * (d * d / var_n + torch.log(var_n)), dim=-1)
    return (weights * (-d / var_n)).sum(dim=-1)


def teacher_noised_score_jacobian(
    model: MDN, c: Tensor, target: Tensor, u: Tensor, alpha: ScalarOrTensor, sigma: ScalarOrTensor
) -> Tuple[Tensor, Tensor]:
    """Return ``(s, J)`` with ``J = d s / d c`` of shape ``(B, n_nodes)``."""
    c_req = c.detach().clone().requires_grad_(True)
    s = teacher_noised_score(model, c_req, target, u, alpha, sigma)
    jac = torch.autograd.grad(s.sum(), c_req)[0]
    return s.detach(), jac.detach()
