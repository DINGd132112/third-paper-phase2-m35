"""M3.5 tests: noisy MDN score vs independent references (density / score / Jacobian) + PF-ODE."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from sadiff.config import deep_merge
from sadiff.data.conditionals import conditional_log_prob
from sadiff.evaluation.evaluate_distribution import (
    _crps_from_samples,
    mixture_crps,
    sample_pf_ode,
)
from sadiff.models.base import alpha_of_sigma
from sadiff.models.mdn import teacher_noised_log_prob
from sadiff.models.noisy_mdn_score import (
    NoisyMDNScore,
    noisy_mdn_score,
    noisy_mdn_score_and_jacobian,
)

torch.set_default_dtype(torch.float64)


@pytest.fixture()
def mdn(m35_teacher):
    return m35_teacher


def _conditional_density(mdn, y: float, c: torch.Tensor, target: int) -> float:
    log_pi, mu, log_scale = mdn(c.view(1, -1), torch.tensor([target]))
    log_n = -0.5 * ((y - mu[0]) / torch.exp(log_scale[0])) ** 2 - log_scale[0] - 0.5 * math.log(2 * math.pi)
    return float(torch.logsumexp(log_pi[0] + log_n, dim=-1).exp())


def test_noisy_score_matches_finite_difference(mdn) -> None:
    c = torch.randn(6, 5, generator=torch.Generator().manual_seed(0))
    target = torch.randint(0, 5, (6,))
    u = torch.randn(6, generator=torch.Generator().manual_seed(1))
    h = 1e-5
    for sigma in (0.15, 0.6, 0.95):
        alpha = float(alpha_of_sigma(sigma))
        got = noisy_mdn_score(mdn, u, c, target, sigma)
        fd = (teacher_noised_log_prob(mdn, c, target, u + h, alpha, sigma)
              - teacher_noised_log_prob(mdn, c, target, u - h, alpha, sigma)) / (2 * h)
        assert torch.allclose(got, fd, atol=1e-7), float((got - fd).abs().max())


def test_noisy_density_matches_direct_convolution(mdn) -> None:
    c = torch.randn(1, 5, generator=torch.Generator().manual_seed(2))
    target = torch.tensor([2])
    sigma = 0.6
    alpha = float(alpha_of_sigma(sigma))

    def direct_density(u_value: float) -> float:
        def integrand(y: float) -> float:
            yt = torch.tensor([y])
            log_pi, mu_c, log_scale_c = mdn(c, target)
            log_n = -0.5 * ((yt - mu_c[0]) / torch.exp(log_scale_c[0])) ** 2 - log_scale_c[0] - 0.5 * math.log(2 * math.pi)
            p = float(torch.logsumexp(log_pi[0] + log_n, dim=-1).exp())
            return p * math.exp(-0.5 * (u_value - alpha * y) ** 2 / sigma ** 2) / (math.sqrt(2 * math.pi) * sigma)
        return quad(integrand, -60.0, 60.0, limit=400, epsabs=1e-13, epsrel=1e-12)[0]

    for u_value in (-1.0, 0.0, 0.8):
        got = float(torch.exp(teacher_noised_log_prob(mdn, c, target, torch.tensor([u_value]), alpha, sigma)))
        ref = direct_density(u_value)
        assert abs(got / ref - 1.0) < 1e-8, (u_value, got, ref)


def test_noisy_jacobian_matches_finite_difference(mdn) -> None:
    c = torch.randn(5, 5, generator=torch.Generator().manual_seed(3))
    target = torch.randint(0, 5, (5,))
    u = 0.6 * torch.randn(5, generator=torch.Generator().manual_seed(4))
    sigma = 0.6
    s, jac = noisy_mdn_score_and_jacobian(mdn, u, c, target, sigma)
    h = 1e-6
    jac_fd = torch.zeros_like(jac)
    for j in range(5):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        sp = noisy_mdn_score(mdn, u, c + dc, target, sigma)
        sm = noisy_mdn_score(mdn, u, c - dc, target, sigma)
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=1e-7), float((jac - jac_fd).abs().max())


def test_frozen_mdn_has_no_parameter_gradients(mdn) -> None:
    score_model = NoisyMDNScore(mdn)
    for parameter in mdn.parameters():
        parameter.grad = None  # clear leftover training gradients
    assert all(not parameter.requires_grad for parameter in mdn.parameters())
    c = torch.randn(4, 5, generator=torch.Generator().manual_seed(5), requires_grad=True)
    target = torch.randint(0, 5, (4,))
    u = torch.randn(4, generator=torch.Generator().manual_seed(6))
    s = score_model.score(u, c, target, 0.5)
    grad = torch.autograd.grad(s.sum(), c)[0]
    assert grad is not None and float(grad.abs().sum()) > 0.0
    assert all(parameter.grad is None for parameter in mdn.parameters())


def test_pf_ode_sampler_recovers_mdn_conditional(m35_cfg, mdn) -> None:
    """Independent check of the PF-ODE sampler against the analytic MDN conditional."""
    cfg = deep_merge(m35_cfg, {"m35": {"eval": {"pf_steps": 200, "n_pf_samples": 1024,
                                                "sigma_start": 0.995, "sigma_min": 1e-3}}})
    c = torch.randn(4, 5, generator=torch.Generator().manual_seed(7))
    target = torch.randint(0, 5, (4,))
    y = torch.randn(4, generator=torch.Generator().manual_seed(8))
    model = NoisyMDNScore(mdn)
    samples = sample_pf_ode(model, c, target, 1024, cfg, torch.device("cpu"), torch.float64,
                            generator=torch.Generator().manual_seed(9))
    assert samples.shape == (4, 1024)
    log_pi, mu, log_scale = mdn(c, target)
    pi = torch.exp(log_pi)
    analytic_mean = (pi * mu).sum(dim=-1)
    sample_mean = samples.mean(dim=1)
    assert torch.allclose(sample_mean, analytic_mean, atol=0.25), (sample_mean - analytic_mean).abs().max()
    analytic_crps = mixture_crps(log_pi, mu, log_scale, y).mean()
    sampled_crps = _crps_from_samples(samples, y)
    assert abs(sampled_crps - float(analytic_crps)) < 0.10, (sampled_crps, float(analytic_crps))
