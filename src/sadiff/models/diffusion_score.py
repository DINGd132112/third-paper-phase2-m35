"""Adapter: epsilon-prediction diffusion network ``ScoreNet`` as a unified ScoreModel."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from .base import ScoreModel, sigma_vector
from .score_net import ScoreNet


class DiffusionScoreModel(ScoreModel):
    """``s = -eps_theta(u, sigma, c) / sigma`` (M2/M3 frozen parameterisation)."""

    def __init__(self, net: ScoreNet):
        super().__init__()
        self.net = net

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        eps = self.net(u, sigma_vec, c, target)
        return -eps / sigma_vec
