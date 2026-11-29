"""Pseudo-targets for Jacobian-aware training (M3).

Each target is a callable ``(u, c, target, alpha, sigma) -> J``. Both consumers
receive the **same** ``(target node, condition, noise level, noise sample, u)``
batch that the student model sees, satisfying the task-book comparability
constraint (docs/PROTOCOL.md §4).
"""

from __future__ import annotations

from .oracle import OracleJacobianTarget
from .teacher import TeacherJacobianTarget

__all__ = ["OracleJacobianTarget", "TeacherJacobianTarget"]
