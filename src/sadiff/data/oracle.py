"""Oracle conditional distribution, noised score and score Jacobian.

All quantities are defined in the **standardised space** of ``splits.Standardizer``
and are the ground truth for M0 tests, M1 teacher comparisons and M3 Jacobian
targets (Oracle-JA arm B only, synthetic upper bound).

The oracle is analytic up to floating point:
- gaussian / mixture: closed-form noised density and score;
- student_t: Gauss-Laguerre scale-mixture quadrature (docs/MATH.md §3.3).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from .conditionals import conditional_log_prob, conditional_score, noised_log_prob, noised_score
from .dgp import SyntheticDGP
from .splits import Standardizer


class Oracle:
    """Analytic conditional distribution of a synthetic DGP in standardised space."""

    def __init__(
        self,
        dgp: SyntheticDGP,
        standardizer: Standardizer,
        dtype: torch.dtype = torch.float64,
        device: torch.device = torch.device("cpu"),
    ):
        self.dgp = dgp
        self.standardizer = standardizer
        self.dtype = dtype
        self.device = device
        self.n_nodes = dgp.params.n_nodes
        self.family = dgp.params.family

        mean, std = standardizer.to_tensors(device, dtype)
        self._mean: Tensor = mean
        self._std: Tensor = std

        n = self.n_nodes
        self._loc_weights = torch.tensor(
            np.array(dgp.loc_coefs, dtype=np.float64), dtype=dtype, device=device
        )  # [dst, src], includes own-lag phi and (Gaussian only) cross-node mean terms
        self._w_weights = torch.tensor(dgp.w_weights, dtype=dtype, device=device)      # [dst, src]
        self._node_scale = torch.tensor(dgp.node_scale, dtype=dtype, device=device)
        self._mixture_c = float(dgp.params.mixture_c)
        self._mixture_m = float(dgp.params.mixture_m)
        self._student_nu = float(dgp.params.student_nu)
        self._student_a = float(dgp.params.student_a)

    # ------------------------------------------------------------------
    # topology
    # ------------------------------------------------------------------
    def true_adjacency(self) -> np.ndarray:
        return self.dgp.true_adjacency()

    # ------------------------------------------------------------------
    # conditional parameters in standardised space
    # ------------------------------------------------------------------
    def params_std(self, node: int, c_std: Tensor) -> Dict[str, Tensor]:
        """Standardised conditional parameters of ``y | c`` for one target node."""
        c_std = c_std.to(dtype=self.dtype, device=self.device)
        c_raw = self._mean.view(1, -1) + self._std.view(1, -1) * c_std
        loc_raw = c_raw @ self._loc_weights[node]
        mean_i = self._mean[node]
        std_i = self._std[node]
        scale_i = self._node_scale[node]
        loc = (loc_raw - mean_i) / std_i

        if self.family == "gaussian":
            scale = torch.full_like(loc, float(scale_i / std_i))
            return {"loc": loc, "scale": scale}
        if self.family == "mixture":
            w_raw = c_raw @ self._w_weights[node]
            pi = torch.sigmoid(self._mixture_c * torch.tanh(w_raw))
            mu_rel_1 = self._mixture_m * (1.0 - pi)
            mu_rel_2 = -self._mixture_m * pi
            var_raw = 1.0 - self._mixture_m ** 2 * pi * (1.0 - pi)
            mu_1 = (loc_raw + scale_i * mu_rel_1 - mean_i) / std_i
            mu_2 = (loc_raw + scale_i * mu_rel_2 - mean_i) / std_i
            var = (scale_i ** 2) * var_raw / (std_i ** 2)
            return {
                "pi": torch.stack([pi, 1.0 - pi], dim=-1),
                "mu": torch.stack([mu_1, mu_2], dim=-1),
                "var": torch.stack([var, var], dim=-1),
            }
        if self.family == "student_t":
            w_raw = c_raw @ self._w_weights[node]
            scale = (scale_i / std_i) * torch.exp(self._student_a * torch.tanh(w_raw))
            return {"loc": loc, "scale": scale, "nu": self._student_nu}
        raise ValueError(f"unknown family: {self.family!r}")

    # ------------------------------------------------------------------
    # data-space conditional density / score
    # ------------------------------------------------------------------
    def conditional_log_prob(self, node: int, y: Tensor, c_std: Tensor) -> Tensor:
        y = y.to(device=self.device, dtype=self.dtype)
        return conditional_log_prob(self.family, self.params_std(node, c_std), y)

    def batch_conditional_log_prob(self, y: Tensor, c_std: Tensor, target: Tensor) -> Tensor:
        """Batched ``log p(y | c)`` handling mixed target nodes."""
        y = torch.as_tensor(y, dtype=self.dtype, device=self.device)
        c_std = torch.as_tensor(c_std, dtype=self.dtype, device=self.device)
        target = torch.as_tensor(target, device=self.device)
        out = torch.zeros(y.shape[0], dtype=self.dtype, device=self.device)
        for node in torch.unique(target).tolist():
            mask = target == int(node)
            out[mask] = self.conditional_log_prob(int(node), y[mask], c_std[mask])
        return out

    def batch_noised_log_prob(self, u: Tensor, c_std: Tensor, target: Tensor, alpha, sigma) -> Tensor:
        """Batched ``log p_sigma(u | c)`` handling mixed target nodes."""
        u = torch.as_tensor(u, dtype=self.dtype, device=self.device)
        c_std = torch.as_tensor(c_std, dtype=self.dtype, device=self.device)
        target = torch.as_tensor(target, device=self.device)
        batch = u.shape[0]
        out = torch.zeros(batch, dtype=self.dtype, device=self.device)
        alpha_t = self._index_level(alpha, batch)
        sigma_t = self._index_level(sigma, batch)
        for node in torch.unique(target).tolist():
            mask = target == int(node)
            out[mask] = self.noised_log_prob(int(node), u[mask], c_std[mask], alpha_t[mask], sigma_t[mask])
        return out

    def conditional_score(self, node: int, y: Tensor, c_std: Tensor) -> Tensor:
        y = y.to(device=self.device, dtype=self.dtype)
        return conditional_score(self.family, self.params_std(node, c_std), y)

    # ------------------------------------------------------------------
    # noised density / score
    # ------------------------------------------------------------------
    def noised_log_prob(self, node: int, u: Tensor, c_std: Tensor, alpha, sigma) -> Tensor:
        return noised_log_prob(self.family, self.params_std(node, c_std), u.to(self.dtype), alpha, sigma)

    def noised_score(self, node: int, u: Tensor, c_std: Tensor, alpha, sigma) -> Tensor:
        return noised_score(self.family, self.params_std(node, c_std), u.to(self.dtype), alpha, sigma)

    # ------------------------------------------------------------------
    # score Jacobian wrt the condition
    # ------------------------------------------------------------------
    def noised_score_and_jacobian(
        self, node: int, u: Tensor, c_std: Tensor, alpha, sigma
    ) -> Tuple[Tensor, Tensor]:
        """Return ``(s, J)`` with ``J = d s / d c_std`` of shape ``(B, n_nodes)``."""
        c = c_std.detach().clone().to(dtype=self.dtype, device=self.device).requires_grad_(True)
        u = u.to(dtype=self.dtype, device=self.device)
        s = self.noised_score(node, u, c, alpha, sigma)
        jac = torch.autograd.grad(s.sum(), c)[0]
        return s.detach(), jac.detach()

    def batch_noised_score_and_jacobian(
        self, u: Tensor, c_std: Tensor, target: Tensor, alpha, sigma
    ) -> Tuple[Tensor, Tensor]:
        """Batched version handling mixed target nodes; returns ``(s, J)`` of shape ``(B,), (B,N)``."""
        u = torch.as_tensor(u, dtype=self.dtype, device=self.device)
        c_std = torch.as_tensor(c_std, dtype=self.dtype, device=self.device)
        target = torch.as_tensor(target, device=self.device)
        batch = u.shape[0]
        s_out = torch.zeros(batch, dtype=self.dtype, device=self.device)
        jac_out = torch.zeros(batch, self.n_nodes, dtype=self.dtype, device=self.device)

        alpha_t = self._index_level(alpha, batch)
        sigma_t = self._index_level(sigma, batch)
        for node in torch.unique(target).tolist():
            mask = target == int(node)
            s_node, jac_node = self.noised_score_and_jacobian(
                int(node), u[mask], c_std[mask], alpha_t[mask], sigma_t[mask]
            )
            s_out[mask] = s_node
            jac_out[mask] = jac_node
        return s_out, jac_out

    def _index_level(self, value, batch: int) -> Tensor:
        if isinstance(value, (int, float)):
            return torch.full((batch,), float(value), dtype=self.dtype, device=self.device)
        value = value.to(dtype=self.dtype, device=self.device)
        if value.dim() == 0:
            return value.expand(batch)
        return value
