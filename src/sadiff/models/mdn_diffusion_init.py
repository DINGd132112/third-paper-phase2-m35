"""Method H (C2): MDN-based initialization of a compatible diffusion condition encoder.

The diffusion network exposes a condition encoder with exactly the same shapes as
the first two linear layers of the MDN trunk (``Linear(2N,128)`` and
``Linear(128,128)``). Only those compatible parameters are transferred; the
mixture heads are never copied (see docs/M35_MATH.md §6).
"""

from __future__ import annotations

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


class EncoderConditionedScoreNet(ScoreModel):
    """Diffusion score net with ``Linear(2N,H)-SiLU-Linear(H,H)`` condition encoder."""

    def __init__(
        self,
        n_nodes: int,
        hidden: Sequence[int] = (128, 128),
        cond_hidden: int = 128,
        sigma_features: int = 8,
        node_embedding: int = 8,
        activation: str = "silu",
    ):
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.cond_hidden = int(cond_hidden)
        self.sigma_features = int(sigma_features)
        self.node_embedding = int(node_embedding)
        self.cond_encoder = nn.Sequential(
            nn.Linear(2 * self.n_nodes, self.cond_hidden), _activation(activation),
            nn.Linear(self.cond_hidden, self.cond_hidden), _activation(activation),
        )
        self.sigma_proj = nn.Sequential(nn.Linear(2 * self.sigma_features, 16), _activation(activation))
        self.node = nn.Embedding(self.n_nodes, self.node_embedding)
        in_dim = 1 + self.cond_hidden + 16 + self.node_embedding
        layers: list[nn.Module] = []
        last = in_dim
        for width in hidden:
            layers += [nn.Linear(last, int(width)), _activation(activation)]
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(last, 1)

    def encode_condition(self, c: Tensor, target: Tensor) -> Tensor:
        onehot = torch.nn.functional.one_hot(target.long(), self.n_nodes).to(dtype=c.dtype)
        return self.cond_encoder(torch.cat([c, onehot], dim=-1))

    def forward(self, u: Tensor, sigma: Tensor, c: Tensor, target: Tensor) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        h = self.encode_condition(c, target)
        x = torch.cat([
            u.view(-1, 1), h,
            self.sigma_proj(fourier_sigma_features(sigma_vec, self.sigma_features)),
            self.node(target.long()),
        ], dim=-1)
        return self.head(self.trunk(x)).squeeze(-1)

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        return -self.forward(u, sigma_vec, c, target) / sigma_vec

    def freeze_cond_encoder(self, freeze: bool = True) -> None:
        for parameter in self.cond_encoder.parameters():
            parameter.requires_grad_(not freeze)

    @classmethod
    def from_config(cls, cfg: Mapping, hidden: Sequence[int] | None = None,
                    cond_hidden: int | None = None) -> "EncoderConditionedScoreNet":
        diffusion = cfg["diffusion"]
        if cond_hidden is None:
            cond_hidden = int(cfg.get("m35", {}).get("init", {}).get("cond_hidden", 128))
        return cls(
            n_nodes=int(cfg["data"]["n_nodes"]),
            hidden=tuple(hidden) if hidden is not None else tuple(int(v) for v in diffusion["hidden"]),
            cond_hidden=int(cond_hidden),
            sigma_features=int(diffusion["sigma_features"]),
            node_embedding=int(diffusion["node_embedding"]),
            activation=str(diffusion.get("activation", "silu")),
        )


def transfer_mdn_encoder(mdn: MDN, model: EncoderConditionedScoreNet) -> dict:
    """Copy compatible MDN trunk parameters into the diffusion condition encoder.

    Only ``trunk[0]`` (Linear(2N,128)) and ``trunk[2]`` (Linear(128,128)) are
    transferred. Returns a report with parameter names, shapes and ratios.
    """
    pairs: Tuple[Tuple[nn.Module, nn.Module], ...] = (
        (mdn.trunk[0], model.cond_encoder[0]),
        (mdn.trunk[2], model.cond_encoder[2]),
    )
    transferred = []
    with torch.no_grad():
        for source, destination in pairs:
            for (name_s, param_s), (name_d, param_d) in zip(
                source.named_parameters(), destination.named_parameters()
            ):
                if tuple(param_s.shape) != tuple(param_d.shape):
                    raise ValueError(f"incompatible shapes: {name_s} {tuple(param_s.shape)} vs "
                                     f"{name_d} {tuple(param_d.shape)}")
                param_d.copy_(param_s)
                transferred.append({
                    "source": f"mdn.trunk[...].{name_s}",
                    "destination": f"cond_encoder[...].{name_d}",
                    "shape": list(param_s.shape),
                    "numel": int(param_s.numel()),
                })
    total = sum(int(p.numel()) for p in model.parameters())
    transferred_numel = sum(int(item["numel"]) for item in transferred)
    return {
        "transferred": transferred,
        "num_transferred": transferred_numel,
        "num_total": total,
        "ratio": transferred_numel / max(total, 1),
        "skipped": ["mdn.head_logits", "mdn.head_mu", "mdn.head_log_scale"],
    }
