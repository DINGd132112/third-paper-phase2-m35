"""MDN teacher math tests (M1): conditional density, noised density/score, Jacobian."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from sadiff.models.mdn import (
    MDN,
    teacher_log_prob,
    teacher_nll,
    teacher_noised_log_prob,
    teacher_noised_score,
    teacher_noised_score_jacobian,
)

torch.set_default_dtype(torch.float64)


def make_model(seed: int = 0) -> MDN:
    torch.manual_seed(seed)
    model = MDN(n_nodes=5, n_components=4, hidden=(32, 32), activation="silu")
    model.eval()
    return model


def make_batch(batch: int = 16, seed: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    c = torch.randn(batch, 5, generator=gen)
    target = torch.randint(0, 5, (batch,), generator=gen)
    y = torch.randn(batch, generator=gen)
    return c, target, y


def test_forward_shapes() -> None:
    model = make_model()
    c, target, _ = make_batch()
    log_pi, mu, log_scale = model(c, target)
    assert log_pi.shape == mu.shape == log_scale.shape == (16, 4)
    assert torch.allclose(torch.exp(log_pi).sum(-1), torch.ones(16))
    assert torch.isfinite(mu).all() and torch.isfinite(log_scale).all()


def test_conditional_density_matches_manual() -> None:
    model = make_model()
    c, target, y = make_batch()
    log_pi, mu, log_scale = model(c, target)
    manual = torch.logsumexp(
        log_pi
        - 0.5 * ((y.view(-1, 1) - mu) / torch.exp(log_scale)) ** 2
        - log_scale
        - 0.5 * np.log(2 * np.pi),
        dim=-1,
    )
    got = teacher_log_prob(model, c, target, y)
    np.testing.assert_allclose(got.detach().numpy(), manual.detach().numpy(), atol=1e-12)


def test_nll_is_negative_log_prob() -> None:
    model = make_model()
    c, target, y = make_batch()
    nll = teacher_nll(model, c, target, y)
    lp = teacher_log_prob(model, c, target, y)
    assert abs(float(nll.detach()) + float(lp.detach().mean())) < 1e-12


@pytest.mark.parametrize("alpha,sigma", [(0.9972, 0.0747), (0.6, 0.8), (0.0753, 0.9972)])
def test_noised_density_matches_convolution(alpha: float, sigma: float) -> None:
    model = make_model()
    c, target, y = make_batch(batch=4)
    # convolve the teacher's conditional mixture with N(0, sigma^2) via quadrature over y
    for i in range(2):
        ci, ti = c[i:i + 1], target[i:i + 1]
        for u in (-1.0, 0.0, 0.7):
            def f(yv: float) -> float:
                return float(
                    torch.exp(teacher_log_prob(model, ci, ti, torch.tensor([yv])))
                    * np.exp(-0.5 * (u - alpha * yv) ** 2 / sigma ** 2) / (np.sqrt(2 * np.pi) * sigma)
                )
            ref, _ = quad(f, -50.0, 50.0, limit=400, epsabs=1e-12, epsrel=1e-11)
            got = float(torch.exp(teacher_noised_log_prob(model, ci, ti, torch.tensor([u]), alpha, sigma)))
            assert abs(got / ref - 1.0) < 1e-8, (u, got, ref)


@pytest.mark.parametrize("alpha,sigma", [(0.9972, 0.0747), (0.6, 0.8), (0.0753, 0.9972)])
def test_noised_score_matches_finite_difference(alpha: float, sigma: float) -> None:
    model = make_model()
    c, target, y = make_batch()
    u = 0.6 * y + 0.8 * torch.randn(16, generator=torch.Generator().manual_seed(3))
    h = 1e-5
    s = teacher_noised_score(model, c, target, u, alpha, sigma)
    s_fd = (
        teacher_noised_log_prob(model, c, target, u + h, alpha, sigma)
        - teacher_noised_log_prob(model, c, target, u - h, alpha, sigma)
    ) / (2 * h)
    assert torch.allclose(s, s_fd, atol=1e-6), float((s - s_fd).abs().max())


def test_noised_score_jacobian_matches_finite_difference() -> None:
    model = make_model()
    c, target, y = make_batch()
    u = 0.6 * y + 0.8 * torch.randn(16, generator=torch.Generator().manual_seed(4))
    alpha, sigma = 0.6, 0.8
    s, jac = teacher_noised_score_jacobian(model, c, target, u, alpha, sigma)
    h = 1e-6
    jac_fd = torch.zeros_like(jac)
    for j in range(5):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        sp = teacher_noised_score(model, c + dc, target, u, alpha, sigma)
        sm = teacher_noised_score(model, c - dc, target, u, alpha, sigma)
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=1e-7), float((jac - jac_fd).abs().max())


def test_score_parameterisation_limit() -> None:
    """With a one-component MDN the noised score must reduce to the Gaussian formula."""
    torch.manual_seed(0)
    model = MDN(n_nodes=5, n_components=1, hidden=(16,), activation="silu")
    model.eval()
    c, target, y = make_batch()
    log_pi, mu, log_scale = model(c, target)
    assert log_pi.shape == (16, 1)
    scale = torch.exp(log_scale)
    alpha, sigma = 0.7, np.sqrt(1 - 0.49)
    u = alpha * y + sigma * torch.randn(16, generator=torch.Generator().manual_seed(7))
    s = teacher_noised_score(model, c, target, u, alpha, sigma)
    s_manual = -(u.view(-1, 1) - alpha * mu).squeeze(-1) / (alpha ** 2 * scale.squeeze(-1) ** 2 + sigma ** 2)
    np.testing.assert_allclose(s.detach().numpy(), s_manual.detach().numpy(), atol=1e-12)
