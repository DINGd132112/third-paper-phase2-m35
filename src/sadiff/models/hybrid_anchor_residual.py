"""Method E: MDN Score Anchor + Residual Diffusion (M3.5).

    s_hybrid(u; c, sigma) = s_{MDN,sigma}(u; c) + r_theta(u, c, sigma)

The MDN anchor is frozen for the main experiment (``HybridAnchorResidual``);
``A2`` (joint fine-tuning) unfreezes it. The residual network predicts a **score
residual** (not an epsilon); training target is ``r* = -eps/sigma - s_{MDN,sigma}``
(see ``losses/residual_dsm.py``).
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import torch
from torch import Tensor

from .base import ScoreModel, alpha_of_sigma, sigma_vector
from .mdn import MDN, teacher_noised_score
from .score_net import ScoreNet


class HybridAnchorResidual(ScoreModel):
    """Frozen MDN anchor + trainable residual score network."""

    def __init__(self, anchor: MDN, residual: ScoreNet, freeze_anchor: bool = True):
        super().__init__()
        self.anchor = anchor
        self.residual = residual
        self.freeze_anchor = bool(freeze_anchor)
        if freeze_anchor:
            self.anchor.eval()
            for parameter in self.anchor.parameters():
                parameter.requires_grad_(False)

    # -- anchor branch ---------------------------------------------------
    def anchor_score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        alpha = alpha_of_sigma(sigma)
        return teacher_noised_score(self.anchor, c, target, u, alpha, sigma)

    def residual_score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        return self.residual(u, sigma_vec, c, target)

    # -- unified interface ----------------------------------------------
    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        return self.anchor_score(u, c, target, sigma) + self.residual_score(u, c, target, sigma)

    # -- A2 joint fine-tuning helpers -----------------------------------
    def unfreeze_anchor(self) -> None:
        self.freeze_anchor = False
        self.anchor.train()
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(True)

    def param_groups(self, residual_lr: float, anchor_lr: float):
        return [
            {"params": list(self.residual.parameters()), "lr": residual_lr},
            {"params": list(self.anchor.parameters()), "lr": anchor_lr},
        ]

    @classmethod
    def from_config(cls, cfg: Mapping, anchor: MDN, residual: Optional[ScoreNet] = None) -> "HybridAnchorResidual":
        net = residual if residual is not None else ScoreNet.from_config(cfg)
        return cls(anchor=anchor, residual=net, freeze_anchor=True)
