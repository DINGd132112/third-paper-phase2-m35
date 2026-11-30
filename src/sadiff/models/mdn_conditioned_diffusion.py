"""Method F: MDN-conditioned Diffusion (M3.5).

The frozen MDN provides differentiable conditional-distribution features
``phi_MDN(c)``; the diffusion score network consumes them in addition to the raw
condition. MDN parameters are frozen, but the feature computation keeps the
computation graph to ``c`` so that ``J = d s / d c`` receives both the raw
condition and MDN-feature contributions (see docs/M35_MATH.md §4).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .base import ScoreModel, sigma_vector
from .mdn import MDN
from .score_net import fourier_sigma_features


def _activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation: {name!r}")


def mdn_features(mdn: MDN, c: Tensor, target: Tensor) -> Tensor:
    """Differentiable distribution features ``phi_MDN(c)`` of dimension ``3K + 3 + K(K-1)/2 + 1``."""
    log_pi, mu, log_scale = mdn(c, target)
    pi = torch.exp(log_pi)
    scale = torch.exp(log_scale)
    k = mu.shape[1]
    entropy = -(pi * log_pi).sum(dim=-1, keepdim=True)
    mean = (pi * mu).sum(dim=-1, keepdim=True)
    second = (pi * (scale ** 2 + mu ** 2)).sum(dim=-1, keepdim=True)
    std = torch.clamp(second - mean ** 2, min=1e-12).sqrt()
    idx = torch.triu_indices(k, k, offset=1, device=mu.device)
    pair = (mu[:, idx[0]] - mu[:, idx[1]]).abs()
    log_range = (log_scale.max(dim=-1, keepdim=True).values
                 - log_scale.min(dim=-1, keepdim=True).values)
    return torch.cat([pi, mu, log_scale, entropy, mean, std, pair, log_range], dim=-1)


class MDNConditionedScoreNet(ScoreModel):
    """``eps_theta(u, sigma, c, phi_MDN(c))``; score ``s = -eps/sigma``."""

    def __init__(
        self,
        n_nodes: int,
        mdn: MDN,
        hidden: Sequence[int] = (128, 128),
        sigma_features: int = 8,
        node_embedding: int = 8,
        activation: str = "silu",
        use_original_condition: bool = True,
    ):
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.mdn = mdn
        self.mdn.eval()
        for parameter in self.mdn.parameters():
            parameter.requires_grad_(False)
        self.use_original_condition = bool(use_original_condition)
        self.sigma_features = int(sigma_features)
        self.node_embedding = int(node_embedding)
        self.feature_dim = 3 * mdn.n_components + 3 + mdn.n_components * (mdn.n_components - 1) // 2 + 1

        self.sigma_proj = nn.Sequential(nn.Linear(2 * self.sigma_features, 16), _activation(activation))
        self.node = nn.Embedding(self.n_nodes, self.node_embedding)
        in_dim = (1 + self.feature_dim + 16 + self.node_embedding
                  + (self.n_nodes if self.use_original_condition else 0))
        layers: list[nn.Module] = []
        last = in_dim
        for width in hidden:
            layers += [nn.Linear(last, int(width)), _activation(activation)]
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(last, 1)

    def forward(self, u: Tensor, sigma: Tensor, c: Tensor, target: Tensor) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        features = mdn_features(self.mdn, c, target)
        parts = [u.view(-1, 1), features,
                 self.sigma_proj(fourier_sigma_features(sigma_vec, self.sigma_features)),
                 self.node(target.long())]
        if self.use_original_condition:
            parts.insert(1, c)
        return self.head(self.trunk(torch.cat(parts, dim=-1))).squeeze(-1)

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        eps = self.forward(u, sigma_vec, c, target)
        return -eps / sigma_vec

    # -- ablation B2: end-to-end fine-tuning ----------------------------
    def unfreeze_mdn(self) -> None:
        self.mdn.train()
        for parameter in self.mdn.parameters():
            parameter.requires_grad_(True)

    def param_groups(self, diffusion_lr: float, mdn_lr: float):
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and not self._is_mdn_param(p)],
             "lr": diffusion_lr},
            {"params": list(self.mdn.parameters()), "lr": mdn_lr},
        ]

    def _is_mdn_param(self, parameter: torch.nn.Parameter) -> bool:
        return any(parameter is p for p in self.mdn.parameters())

    @classmethod
    def from_config(cls, cfg: Mapping, mdn: MDN, use_original_condition: bool = True,
                    hidden: Sequence[int] | None = None) -> "MDNConditionedScoreNet":
        diffusion = cfg["diffusion"]
        return cls(
            n_nodes=int(cfg["data"]["n_nodes"]),
            mdn=mdn,
            hidden=tuple(hidden) if hidden is not None else tuple(int(v) for v in diffusion["hidden"]),
            sigma_features=int(diffusion["sigma_features"]),
            node_embedding=int(diffusion["node_embedding"]),
            activation=str(diffusion.get("activation", "silu")),
            use_original_condition=use_original_condition,
        )
