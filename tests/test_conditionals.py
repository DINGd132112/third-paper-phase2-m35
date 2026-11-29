"""Conditional / noised density and score tests (M0 math)."""

from __future__ import annotations

from math import lgamma
from typing import Dict

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from sadiff.data.conditionals import (
    conditional_log_prob,
    conditional_score,
    gl_constants,
    noised_log_prob,
    noised_score,
)

torch.set_default_dtype(torch.float64)

FAMILIES = ("gaussian", "mixture", "student_t")
LEVELS = ((0.9972, 0.0747), (0.9, 0.4359), (0.6, 0.8), (0.0753, 0.9972))


def make_params(family: str, batch: int = 16, seed: int = 0) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    loc = torch.randn(batch, generator=gen) * 0.5
    if family == "gaussian":
        return {"loc": loc, "scale": torch.exp(0.3 * torch.randn(batch, generator=gen))}
    if family == "mixture":
        pi = torch.softmax(torch.randn(batch, 3, generator=gen), dim=-1)
        mu = torch.randn(batch, 3, generator=gen)
        var = torch.exp(0.4 * torch.randn(batch, 3, generator=gen))
        return {"pi": pi, "mu": mu, "var": var}
    if family == "student_t":
        return {"loc": loc, "scale": torch.exp(0.3 * torch.randn(batch, generator=gen)), "nu": 5.0}
    raise ValueError(family)


def _single(params: Dict[str, torch.Tensor], i: int) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, value in params.items():
        out[key] = value[i:i + 1] if isinstance(value, torch.Tensor) else value
    return out


def _density_ref(family: str, params: Dict[str, torch.Tensor], u: float, alpha: float, sigma: float,
                 i: int = 0) -> float:
    """Direct convolution reference: int p(y | c) N(u; alpha y, sigma) dy.

    For the Student-t family the integral is evaluated through the exact Gaussian
    scale-mixture representation (independent of the Gauss-Laguerre implementation):

        p_sigma(u) = int_0^inf Gamma(g; nu/2, 1) N(u; alpha loc, alpha^2 scale^2 nu/(2g) + sigma^2) dg
    """
    single = _single(params, i)
    if family != "student_t":
        def f(y: float) -> float:
            return float(
                torch.exp(conditional_log_prob(family, single, torch.tensor([y])))
                * np.exp(-0.5 * (u - alpha * y) ** 2 / sigma ** 2) / (np.sqrt(2 * np.pi) * sigma)
            )
        value, _ = quad(f, -400.0, 400.0, limit=800, epsabs=1e-13, epsrel=1e-11)
        return value

    loc = float(single["loc"][0])
    scale = float(single["scale"][0])
    nu = float(single["nu"])
    a = nu / 2.0

    def g_integrand(g: float) -> float:
        var = alpha ** 2 * scale ** 2 * nu / (2.0 * g) + sigma ** 2
        path = np.exp(-0.5 * (u - alpha * loc) ** 2 / var) / np.sqrt(2 * np.pi * var)
        return path * np.exp((a - 1.0) * np.log(g) - g - lgamma(a))

    points = [max(a - 1.0, 1e-8)] if a > 0 else None
    value, _ = quad(g_integrand, 0.0, 300.0, limit=400, epsabs=1e-14, epsrel=1e-13)
    return value


@pytest.mark.parametrize("family", FAMILIES)
def test_noised_density_matches_convolution(family: str) -> None:
    params = make_params(family)
    for alpha, sigma in LEVELS[1:3]:
        for u in (-1.2, -0.3, 0.0, 0.7, 1.5):
            got = float(torch.exp(noised_log_prob(family, _single(params, 0), torch.tensor([u]), alpha, sigma)))
            ref = _density_ref(family, params, u, alpha, sigma, i=0)
            assert abs(got / ref - 1.0) < 1e-6, (family, alpha, sigma, u, got, ref)


@pytest.mark.parametrize("family", FAMILIES)
def test_noised_score_matches_finite_difference(family: str) -> None:
    params = make_params(family)
    u = torch.randn(16, generator=torch.Generator().manual_seed(1))
    h = 1e-5
    for alpha, sigma in LEVELS:
        s = noised_score(family, params, u, alpha, sigma)
        s_fd = (
            noised_log_prob(family, params, u + h, alpha, sigma)
            - noised_log_prob(family, params, u - h, alpha, sigma)
        ) / (2 * h)
        assert torch.allclose(s, s_fd, atol=2e-6), (family, sigma, float((s - s_fd).abs().max()))


@pytest.mark.parametrize("family", FAMILIES)
def test_conditional_score_matches_finite_difference(family: str) -> None:
    params = make_params(family)
    y = torch.randn(16, generator=torch.Generator().manual_seed(2))
    h = 1e-5
    s = conditional_score(family, params, y)
    s_fd = (
        conditional_log_prob(family, params, y + h) - conditional_log_prob(family, params, y - h)
    ) / (2 * h)
    assert torch.allclose(s, s_fd, atol=2e-6), (family, float((s - s_fd).abs().max()))


def test_mixture_conditional_density_normalised() -> None:
    params = {"pi": torch.tensor([[0.25, 0.75]]), "mu": torch.tensor([[-1.0, 0.8]]),
              "var": torch.tensor([[0.5, 1.2]])}
    grid = torch.linspace(-60.0, 60.0, 20001)
    total = torch.trapz(torch.exp(conditional_log_prob("mixture", params, grid)), grid)
    assert abs(float(total) - 1.0) < 1e-5


def test_student_t_noised_density_vs_scale_mixture_quadrature() -> None:
    loc = np.array([-0.4, 0.2, 0.9, 1.5, -1.1, 0.0])
    scale = np.array([0.6, 1.1, 1.7, 0.9, 1.3, 0.4])
    params = {"loc": torch.tensor(loc), "scale": torch.tensor(scale), "nu": 5.0}
    z = np.array([-2.0, 0.0, 1.5, -1.0, 2.5, 0.5])
    for alpha, sigma in LEVELS:
        us = alpha * loc + sigma * z
        got = np.exp(noised_log_prob("student_t", params, torch.tensor(us), alpha, sigma).numpy())
        ref = np.array([
            _density_ref("student_t", params, float(us[i]), alpha, sigma, i=i) for i in range(6)
        ])
        rel = np.abs(got - ref) / ref
        assert rel.max() < 1e-5, (alpha, sigma, rel)


def test_gl_weights_normalised() -> None:
    xi, wi = gl_constants(torch.device("cpu"), torch.float64)
    a = 2.5
    log_w = torch.log(wi) + (a - 1.0) * torch.log(xi) - torch.lgamma(torch.tensor(a, dtype=torch.float64))
    assert abs(float(torch.exp(log_w).sum()) - 1.0) < 1e-5


def test_student_t_density_accuracy_documented_ranges() -> None:
    """Documented accuracy range of the 128-node Gauss-Laguerre implementation.

    Reference: independent Gaussian scale-mixture quadrature (``_density_ref``).
    Over all noise levels and a range of conditional scales, the relative density
    error must stay below 1e-4 in the bulk (density >= 1e-6).  Extreme tails
    (density below 1e-10) are documented as degraded in docs/MATH.md §3.3.
    """
    nu = 5.0
    for level in (0, 5, 10, 15, 19):
        theta = (level + 1) * np.pi / 42.0
        alpha, sigma = float(np.cos(theta)), float(np.sin(theta))
        for scale in (0.4, 0.8, 1.3):
            params = {"loc": torch.tensor([0.2]), "scale": torch.tensor([scale]), "nu": nu}
            for tval in (0.0, 2.0, 4.0, 5.5):
                u = alpha * 0.2 + alpha * scale * tval
                got = float(torch.exp(noised_log_prob("student_t", params, torch.tensor([u]), alpha, sigma)))
                ref = _density_ref("student_t", params, u, alpha, sigma, i=0)
                assert ref > 0.0
                if ref >= 1e-6:
                    assert abs(got / ref - 1.0) < 1e-4, (level, scale, tval, got, ref)
