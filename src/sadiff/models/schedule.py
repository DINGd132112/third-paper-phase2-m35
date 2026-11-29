"""VP noise schedule with the frozen grid of docs/PROTOCOL.md §2.

``alpha(sigma) = sqrt(1 - sigma^2)``; levels ``k = 0..K-1``::

    theta_k = (k+1) * pi / (2 (K+1)),  alpha_k = cos(theta_k),  sigma_k = sin(theta_k)

Continuous training noise levels sample ``k ~ U[0, K-1]`` (linear in theta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class VPSchedule:
    n_levels: int

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "VPSchedule":
        n_levels = int(cfg["schedule"]["n_levels"])
        if n_levels < 2:
            raise ValueError("schedule.n_levels must be >= 2")
        return cls(n_levels=n_levels)

    def theta(self, k: Tensor) -> Tensor:
        return (k + 1.0) * math.pi / (2.0 * (self.n_levels + 1))

    def alpha_sigma(self, k: Tensor) -> Tuple[Tensor, Tensor]:
        theta = self.theta(k)
        return torch.cos(theta), torch.sin(theta)

    def grid(
        self, device: torch.device, dtype: torch.dtype, indices: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Discrete alpha/sigma grid, optionally restricted to level indices."""
        if indices is None:
            indices = torch.arange(self.n_levels, device=device)
        else:
            indices = indices.to(device=device, dtype=torch.float64)
        return self.alpha_sigma(indices.to(dtype=dtype))

    def sample_k(self, n: int, generator: torch.Generator, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Continuous noise-level index in ``[0, K-1]``."""
        k = torch.rand(int(n), generator=generator, device=device, dtype=dtype) * (self.n_levels - 1)
        return k
