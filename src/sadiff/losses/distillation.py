"""MDN score distillation loss (M3.5 method G).

Teacher score ``s_T`` is computed by a frozen, stop-gradient data-driven MDN at the
**same** ``(u, c, sigma)`` as the student score ``s_S``:
    L_distill = E || s_S - s_T ||^2,      L = L_DSM + beta * L_distill.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def distillation_loss(s_student: Tensor, s_teacher: Tensor,
                      weight: Optional[Tensor] = None) -> Tensor:
    err2 = (s_student - s_teacher.detach()) ** 2
    if weight is not None:
        err2 = err2 * weight
    return err2.mean()


def dsm_plus_distillation(dsm: Tensor, distill: Tensor, beta: float) -> Tensor:
    if beta < 0:
        raise ValueError("distillation beta must be non-negative")
    return dsm + float(beta) * distill
