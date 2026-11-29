"""Conditional densities in standardised space and their VP-noised counterparts.

All functions operate on the *standardised* target ``y`` and condition ``c``.
Family-specific parameter dictionaries:

- ``gaussian`` : ``{"loc": (B,), "scale": (B,)}``
- ``mixture``  : ``{"pi": (B,K), "mu": (B,K), "var": (B,K)}``
- ``student_t``: ``{"loc": (B,), "scale": (B,), "nu": float}``

Noised variable: ``u = alpha * y + sigma * eps`` with ``alpha**2 + sigma**2 = 1``.
The Student-t convolution is evaluated with a Gauss-Laguerre scale-mixture
quadrature (128 nodes; see docs/MATH.md §3.3).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple, Union

import numpy as np
import torch
from torch import Tensor

ScalarOrTensor = Union[float, Tensor]

GL_NODES = 128


@lru_cache(maxsize=8)
def _gl_numpy(n: int = GL_NODES) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2 or n > 128:
        raise ValueError(f"Gauss-Laguerre node count must be in [2, 128], got {n}")
    xi, wi = np.polynomial.laguerre.laggauss(n)
    return np.asarray(xi, dtype=np.float64), np.asarray(wi, dtype=np.float64)


@lru_cache(maxsize=16)
def _gl_torch(device: str, dtype_name: str) -> Tuple[Tensor, Tensor]:
    xi, wi = _gl_numpy()
    dtype = getattr(torch, dtype_name)
    return (
        torch.tensor(xi, dtype=dtype, device=device),
        torch.tensor(wi, dtype=dtype, device=device),
    )


def gl_constants(device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
    """Gauss-Laguerre nodes/weights for ``int_0^inf e^{-x} h(x) dx``."""
    return _gl_torch(str(device), str(dtype).replace("torch.", ""))


def _col(value: ScalarOrTensor, ref: Tensor) -> Tensor:
    """Broadcast a scalar / (B,) / (B,1) tensor to shape (B,1)."""
    if isinstance(value, (int, float)):
        value = torch.as_tensor(float(value), dtype=ref.dtype, device=ref.device)
    if value.dim() == 0:
        return value.view(1, 1).expand(ref.shape[0], 1)
    if value.dim() == 1:
        return value.view(-1, 1)
    return value


def _t_log_pdf(t: Tensor, nu: float) -> Tensor:
    return (
        torch.lgamma(torch.tensor((nu + 1.0) / 2.0, dtype=t.dtype, device=t.device))
        - torch.lgamma(torch.tensor(nu / 2.0, dtype=t.dtype, device=t.device))
        - 0.5 * np.log(nu * np.pi)
        - 0.5 * (nu + 1.0) * torch.log1p(t * t / nu)
    )


def _t_log_weights(nu: float, dtype: torch.dtype, device: torch.device) -> Tensor:
    xi, wi = gl_constants(device, dtype)
    a = nu / 2.0
    return torch.log(wi) + (a - 1.0) * torch.log(xi) - torch.lgamma(torch.tensor(a, dtype=dtype, device=device))


# ---------------------------------------------------------------------------
# conditional (data-space) log density
# ---------------------------------------------------------------------------
def conditional_log_prob(family: str, params: Dict[str, Tensor], y: Tensor) -> Tensor:
    """log p(y | c) in standardised space."""
    if family == "gaussian":
        loc, scale = params["loc"], params["scale"]
        z = (y - loc) / scale
        return -0.5 * z * z - torch.log(scale) - 0.5 * np.log(2.0 * np.pi)
    if family == "mixture":
        pi, mu, var = params["pi"], params["mu"], params["var"]
        log_n = -0.5 * ((y.view(-1, 1) - mu) ** 2 / var + torch.log(var) + np.log(2.0 * np.pi))
        return torch.logsumexp(torch.log(pi + 1e-30) + log_n, dim=-1)
    if family == "student_t":
        loc, scale, nu = params["loc"], params["scale"], float(params["nu"])
        return _t_log_pdf((y - loc) / scale, nu) - torch.log(scale)
    raise ValueError(f"unknown family: {family!r}")


# ---------------------------------------------------------------------------
# noised log density
# ---------------------------------------------------------------------------
def noised_log_prob(family: str, params: Dict[str, Tensor], u: Tensor, alpha: ScalarOrTensor,
                    sigma: ScalarOrTensor) -> Tensor:
    """log p_sigma(u | c) for ``u = alpha * y + sigma * eps``."""
    alpha_c = _col(alpha, u)
    sigma_c = _col(sigma, u)
    if family == "gaussian":
        loc = params["loc"].view(-1, 1)
        scale = params["scale"].view(-1, 1)
        var = alpha_c ** 2 * scale ** 2 + sigma_c ** 2
        d = u.view(-1, 1) - alpha_c * loc
        return (-0.5 * (d * d / var + torch.log(var) + np.log(2.0 * np.pi))).squeeze(-1)
    if family == "mixture":
        mu, var = params["mu"], params["var"]
        pi = params["pi"]
        v = alpha_c ** 2 * var + sigma_c ** 2
        d = u.view(-1, 1) - alpha_c * mu
        log_n = -0.5 * (d * d / v + torch.log(v) + np.log(2.0 * np.pi))
        return torch.logsumexp(torch.log(pi + 1e-30) + log_n, dim=-1)
    if family == "student_t":
        loc = params["loc"].view(-1, 1)
        scale = params["scale"].view(-1, 1)
        nu = float(params["nu"])
        xi, _ = gl_constants(u.device, u.dtype)
        log_w = _t_log_weights(nu, u.dtype, u.device)
        v = alpha_c ** 2 * scale ** 2 * nu / (2.0 * xi).view(1, -1) + sigma_c ** 2
        d = u.view(-1, 1) - alpha_c * loc
        log_n = -0.5 * (d * d / v + torch.log(v) + np.log(2.0 * np.pi))
        return torch.logsumexp(log_n + log_w.view(1, -1), dim=-1)
    raise ValueError(f"unknown family: {family!r}")


# ---------------------------------------------------------------------------
# noised score
# ---------------------------------------------------------------------------
def noised_score(family: str, params: Dict[str, Tensor], u: Tensor, alpha: ScalarOrTensor,
                 sigma: ScalarOrTensor) -> Tensor:
    """s_sigma(u | c) = d/du log p_sigma(u | c)."""
    alpha_c = _col(alpha, u)
    sigma_c = _col(sigma, u)
    if family == "gaussian":
        loc = params["loc"].view(-1, 1)
        scale = params["scale"].view(-1, 1)
        var = alpha_c ** 2 * scale ** 2 + sigma_c ** 2
        return (-(u.view(-1, 1) - alpha_c * loc) / var).squeeze(-1)
    if family == "mixture":
        mu, var, pi = params["mu"], params["var"], params["pi"]
        v = alpha_c ** 2 * var + sigma_c ** 2
        d = u.view(-1, 1) - alpha_c * mu
        log_n = -0.5 * (d * d / v + torch.log(v))
        weights = torch.softmax(torch.log(pi + 1e-30) + log_n, dim=-1)
        return (weights * (-d / v)).sum(dim=-1)
    if family == "student_t":
        loc = params["loc"].view(-1, 1)
        scale = params["scale"].view(-1, 1)
        nu = float(params["nu"])
        xi, _ = gl_constants(u.device, u.dtype)
        log_w = _t_log_weights(nu, u.dtype, u.device)
        v = alpha_c ** 2 * scale ** 2 * nu / (2.0 * xi).view(1, -1) + sigma_c ** 2
        d = u.view(-1, 1) - alpha_c * loc
        log_n = -0.5 * (d * d / v + torch.log(v))
        weights = torch.softmax(log_n + log_w.view(1, -1), dim=-1)
        return (weights * (-d / v)).sum(dim=-1)
    raise ValueError(f"unknown family: {family!r}")


# ---------------------------------------------------------------------------
# data-space score (sigma = 0): useful for M0 tests of the conditional density
# ---------------------------------------------------------------------------
def conditional_score(family: str, params: Dict[str, Tensor], y: Tensor, create_graph: bool = False) -> Tensor:
    """d/dy log p(y | c), computed with automatic differentiation."""
    y_req = y.detach().clone().requires_grad_(True)
    logp = conditional_log_prob(family, params, y_req)
    grad = torch.autograd.grad(logp.sum(), y_req, create_graph=create_graph)[0]
    return grad
