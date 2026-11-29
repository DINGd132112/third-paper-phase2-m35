"""Oracle-Jacobian pseudo target (arm B, synthetic upper-bound diagnostic only)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..data.oracle import Oracle


class OracleJacobianTarget:
    """Returns ``d s_oracle / d c`` at the provided ``(u, c, target, alpha, sigma)``."""

    kind = "oracle"

    def __init__(self, oracle: Oracle, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        self.oracle = oracle
        self.device = device
        self.dtype = dtype

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        _, jac = self.oracle.batch_noised_score_and_jacobian(u, c, target, alpha, sigma)
        if self.device is not None or self.dtype is not None:
            jac = jac.to(
                device=self.device if self.device is not None else jac.device,
                dtype=self.dtype if self.dtype is not None else jac.dtype,
            )
        return jac
