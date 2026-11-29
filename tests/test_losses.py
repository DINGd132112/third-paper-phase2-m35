"""Loss tests (M3 math): DSM optimality / score parameterisation, Jacobian loss, autodiff."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from sadiff.data.conditionals import noised_score
from sadiff.losses.dsm import dsm_loss
from sadiff.losses.jacobian import jacobian_loss

torch.set_default_dtype(torch.float64)


def test_score_parameterisation_tweedie_identity() -> None:
    """For a Gaussian conditional the DSM optimum satisfies eps* = -sigma * s*."""
    alpha, sigma = 0.6, 0.8
    u = torch.linspace(-4.0, 4.0, 17)
    for loc_value, scale_value in ((0.4, 0.7), (-1.2, 1.3), (0.0, 0.5)):
        params = {
            "loc": torch.full_like(u, loc_value),
            "scale": torch.full_like(u, scale_value),
        }
        s = noised_score("gaussian", params, u, alpha, sigma)
        var = alpha ** 2 * scale_value ** 2 + sigma ** 2
        eps_star = sigma * (u - alpha * loc_value) / var
        assert torch.allclose(eps_star, -sigma * s, atol=1e-12)


def test_dsm_loss_value() -> None:
    eps = torch.tensor([0.5, -0.5, 1.0])
    pred = torch.tensor([0.0, 0.0, 0.0])
    assert abs(float(dsm_loss(pred, eps)) - (0.25 + 0.25 + 1.0) / 3.0) < 1e-12
    weight = torch.tensor([1.0, 1.0, 2.0])
    expected = (0.25 + 0.25 + 2.0 * 1.0) / 3.0
    assert abs(float(dsm_loss(pred, eps, weight)) - expected) < 1e-12


def test_jacobian_loss_zero_and_weighting() -> None:
    jac = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert abs(float(jacobian_loss(jac, jac))) < 1e-14
    target = torch.zeros_like(jac)
    value = jacobian_loss(jac, target)
    expected = float((jac ** 2).mean())
    assert abs(float(value) - expected) < 1e-12
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    weighted = jacobian_loss(jac, target, weight=weight)
    assert abs(float(weighted) - float((jac ** 2 * weight).mean())) < 1e-12


def test_jacobian_autodiff_matches_finite_difference() -> None:
    """J = d/dc (-eps(u, sigma, c)/sigma) via autodiff must match central differences."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    batch = 8
    u = torch.randn(batch)
    sigma = torch.rand(batch) * 0.8 + 0.1
    c = torch.randn(batch, 3, requires_grad=True)
    eps = net(torch.cat([u[:, None], sigma[:, None], c], -1)).squeeze(-1)
    score = -eps / sigma
    jac = torch.autograd.grad(score.sum(), c, create_graph=True)[0]
    h = 1e-5
    jac_fd = torch.zeros_like(jac)
    for j in range(3):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        with torch.no_grad():
            sp = -net(torch.cat([u[:, None], sigma[:, None], c + dc], -1)).squeeze(-1) / sigma
            sm = -net(torch.cat([u[:, None], sigma[:, None], c - dc], -1)).squeeze(-1) / sigma
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=1e-8), float((jac - jac_fd).abs().max())
    loss = jacobian_loss(jac, torch.zeros_like(jac))
    loss.backward()
    grads = [p.grad for p in net.parameters()]
    assert all(g is not None for g in grads[:-1])
    # L_J is independent of the output-layer bias (documented in MATH §6.2)
    assert grads[-1] is None or float(grads[-1].abs().max()) < 1e-12
