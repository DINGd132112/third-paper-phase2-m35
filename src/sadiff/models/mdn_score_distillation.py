"""Method G (C1): MDN score distillation (teacher wrapper + student model).

Teacher: frozen MDN noisy score ``s_T = s_{MDN,sigma}(u; c)`` (stop-gradient).
Student: standard epsilon diffusion network; score ``s_S = -eps_theta/sigma``.
Loss: ``L = L_DSM + beta * E||s_S - s_T||^2`` (see ``losses/distillation.py``).
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from .base import ScoreModel, alpha_of_sigma, sigma_vector
from .mdn import MDN, teacher_noised_score
from .score_net import ScoreNet


class MDNScoreTeacher:
    """Frozen data-driven MDN teacher providing noisy scores at the student's (u, c, sigma)."""

    def __init__(self, mdn: MDN):
        self.mdn = mdn
        self.mdn.eval()
        for parameter in self.mdn.parameters():
            parameter.requires_grad_(False)

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        alpha = alpha_of_sigma(sigma)
        return teacher_noised_score(self.mdn, c, target, u, alpha, sigma)

    def score_and_jacobian(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tuple[Tensor, Tensor]:
        c_req = c.detach().clone().requires_grad_(True)
        s = self.score(u, c_req, target, sigma)
        jac = torch.autograd.grad(s.sum(), c_req)[0]
        return s.detach(), jac.detach()


class DistilledDiffusion(ScoreModel):
    """Student diffusion model trained with DSM + MDN score distillation."""

    def __init__(self, student: ScoreNet, teacher: MDNScoreTeacher, beta: float = 1.0):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.beta = float(beta)

    def score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        sigma_vec = sigma_vector(sigma, u)
        eps = self.student(u, sigma_vec, c, target)
        return -eps / sigma_vec

    def teacher_score(self, u: Tensor, c: Tensor, target: Tensor, sigma) -> Tensor:
        return self.teacher.score(u, c, target, sigma)
