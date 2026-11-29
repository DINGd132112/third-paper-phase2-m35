"""Data-driven teacher Jacobian pseudo target (arms C and D; non-oracle supervision).

The teacher is fitted on **Train only** by M1 machinery and must be frozen
(``eval()`` + ``requires_grad_(False)``) before being used as a target.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..evaluation.providers import TeacherProvider
from ..models.mdn import MDN


class TeacherJacobianTarget:
    """Returns ``d s_teacher / d c`` at the provided ``(u, c, target, alpha, sigma)``."""

    kind = "teacher"

    def __init__(self, teacher: MDN):
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        self.teacher = teacher
        self.provider = TeacherProvider(teacher)

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        _, jac = self.provider(u, c, target, alpha, sigma)
        return jac
