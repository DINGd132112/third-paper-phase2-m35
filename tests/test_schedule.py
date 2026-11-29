"""VP noise schedule tests (M0/M2 math)."""

from __future__ import annotations

from pathlib import Path

import math

import pytest
import torch

from sadiff.config import load_config
from sadiff.models.schedule import VPSchedule

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def schedule() -> VPSchedule:
    cfg = load_config(CONFIG_DIR / "base.yaml")
    return VPSchedule.from_config(cfg)


def test_n_levels(schedule: VPSchedule) -> None:
    assert schedule.n_levels == 20


def test_vp_identity(schedule: VPSchedule) -> None:
    alphas, sigmas = schedule.grid(torch.device("cpu"), torch.float64)
    assert torch.allclose(alphas ** 2 + sigmas ** 2, torch.ones_like(alphas), atol=1e-12)


def test_grid_formula(schedule: VPSchedule) -> None:
    alphas, sigmas = schedule.grid(torch.device("cpu"), torch.float64)
    for k in range(schedule.n_levels):
        theta = (k + 1) * math.pi / (2 * (schedule.n_levels + 1))
        assert abs(float(sigmas[k]) - math.sin(theta)) < 1e-12
        assert abs(float(alphas[k]) - math.cos(theta)) < 1e-12


def test_grid_monotone(schedule: VPSchedule) -> None:
    alphas, sigmas = schedule.grid(torch.device("cpu"), torch.float64)
    assert torch.all(alphas[1:] < alphas[:-1])
    assert torch.all(sigmas[1:] > sigmas[:-1])
    assert float(sigmas[0]) > 0.0 and float(sigmas[-1]) < 1.0


def test_continuous_sampling(schedule: VPSchedule) -> None:
    gen = torch.Generator().manual_seed(0)
    k = schedule.sample_k(64, gen, torch.device("cpu"), torch.float64)
    assert k.shape == (64,)
    assert float(k.min()) >= 0.0 and float(k.max()) <= schedule.n_levels - 1
    alpha, sigma = schedule.alpha_sigma(k)
    assert torch.allclose(alpha ** 2 + sigma ** 2, torch.ones_like(alpha), atol=1e-12)
