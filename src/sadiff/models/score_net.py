"""VP epsilon-prediction score network (M2).

The network predicts the noise ``eps`` given the noised target ``u``, the noise
scale ``sigma``, the standardised condition ``c`` and the target-node index.
The score follows the frozen parameterisation ``s = -eps / sigma``.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor


def _activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"unknown activation: {name!r}")


def fourier_sigma_features(sigma: Tensor, n_features: int) -> Tensor:
    """``[sin(pi j sigma), cos(pi j sigma)]_{j=1..F}`` of shape ``(B, 2F)``."""
    sigma = sigma.view(-1)
    freqs = torch.arange(1, int(n_features) + 1, device=sigma.device, dtype=sigma.dtype) * math.pi
    x = sigma.view(-1, 1) * freqs.view(1, -1)
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)


class ScoreNet(nn.Module):
    """MLP epsilon-prediction network for the VP conditional diffusion."""

    def __init__(
        self,
        n_nodes: int,
        hidden: Sequence[int] = (128, 128),
        sigma_features: int = 8,
        node_embedding: int = 8,
        activation: str = "silu",
    ):
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.sigma_features = int(sigma_features)
        self.node_embedding = int(node_embedding)

        self.sigma_proj = nn.Sequential(
            nn.Linear(2 * self.sigma_features, 16), _activation(activation)
        )
        self.node = nn.Embedding(self.n_nodes, self.node_embedding)
        in_dim = 1 + self.n_nodes + 16 + self.node_embedding
        layers: list[nn.Module] = []
        last = in_dim
        for width in hidden:
            layers += [nn.Linear(last, int(width)), _activation(activation)]
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(last, 1)

    def forward(self, u: Tensor, sigma: Tensor, c: Tensor, target: Tensor) -> Tensor:
        sig = torch.as_tensor(sigma, dtype=c.dtype, device=c.device)
        if sig.dim() == 0:
            sig = sig.expand(u.shape[0])
        features = torch.cat(
            [u.view(-1, 1), c, self.sigma_proj(fourier_sigma_features(sig, self.sigma_features)),
             self.node(target.long())],
            dim=-1,
        )
        return self.head(self.trunk(features)).squeeze(-1)

    @classmethod
    def from_config(cls, cfg: Mapping) -> "ScoreNet":
        diffusion = cfg["diffusion"]
        return cls(
            n_nodes=int(cfg["data"]["n_nodes"]),
            hidden=tuple(int(v) for v in diffusion["hidden"]),
            sigma_features=int(diffusion["sigma_features"]),
            node_embedding=int(diffusion["node_embedding"]),
            activation=str(diffusion.get("activation", "silu")),
        )


def diffusion_score(model: ScoreNet, u: Tensor, sigma: Tensor, c: Tensor, target: Tensor) -> Tensor:
    """Frozen score conversion ``s = -eps_theta / sigma``."""
    sigma = torch.as_tensor(sigma, dtype=u.dtype, device=u.device)
    if sigma.dim() == 0:
        sigma = sigma.expand(u.shape[0])
    eps = model(u, sigma, c, target)
    return -eps / sigma
