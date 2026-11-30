"""M3.5 protocol tests: registry, config freeze, aggregation helpers, Test Guard, CRPS math."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sadiff.config import load_config
from sadiff.evaluation.evaluate_distribution import mixture_crps, mixture_nll
from sadiff.evaluation.evaluate_hybrid import evaluate_model
from sadiff.models.mdn import teacher_log_prob
from sadiff.models.noisy_mdn_score import NoisyMDNScore
from sadiff.experiments.m35_aggregation import _holm, _mean_sd, _signflip_pvalue, _steps_to_fraction
from sadiff.experiments.m35_configs import (
    ABLATION_METHODS,
    ALL_METHODS,
    MAIN_METHODS,
    apply_smoke_overrides,
    get_method,
    load_m35_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_registry_completeness() -> None:
    ids = [spec.method_id for spec in ALL_METHODS]
    assert len(ids) == len(set(ids))
    assert {spec.method_id for spec in MAIN_METHODS} == {"D0", "A", "B", "C", "D1", "E", "F", "G", "H"}
    ablation_ids = {spec.method_id for spec in ABLATION_METHODS}
    assert ablation_ids == {"A0", "A2", "A_wide", "B2", "B3", "G_beta_0.1", "G_beta_10",
                            "H_random", "H_init_only", "H_frozen"}
    with pytest.raises(KeyError):
        get_method("not-a-method")


def test_m35_config_freeze() -> None:
    cfg = load_m35_config(CONFIG_DIR / "m35.yaml")
    assert cfg["m35"]["lambda_j"] == 0.03
    assert len(cfg["m35"]["seeds"]) == 10
    assert cfg["m35"]["distillation"]["beta_main"] == 1.0
    assert set(cfg["m35"]["eval"]) >= {"n_dist_samples", "n_pf_samples", "pf_steps"}
    smoke = apply_smoke_overrides(cfg)
    assert smoke["diffusion"]["steps"] < cfg["diffusion"]["steps"]
    assert smoke["m35"]["seeds"] == [0]
    assert smoke["m35"]["smoke"] is True


def test_aggregation_helpers() -> None:
    stats = _mean_sd([1.0, 2.0, 3.0])
    assert abs(stats["mean"] - 2.0) < 1e-12
    assert abs(stats["sd"] - 1.0) < 1e-12
    assert _mean_sd([])["n"] == 0
    diffs = np.ones(10, dtype=np.float64) * 0.5
    assert _signflip_pvalue(diffs) < 0.01
    holm = _holm({"a": 0.001, "b": 0.02, "c": 0.5})
    assert holm["a"] <= holm["b"] <= holm["c"]
    history = [{"step": 100, "val_dsm": 1.0}, {"step": 200, "val_dsm": 0.8},
               {"step": 300, "val_dsm": 0.6}]
    assert _steps_to_fraction(history, 0.90) == 300.0


def test_test_guard_is_enforced(data) -> None:
    cfg, splits, oracle, schedule, teacher, device, dtype = data[:7]
    score_model = NoisyMDNScore(teacher).to(device)
    with pytest.raises(PermissionError):
        evaluate_model(score_model, oracle, splits, schedule, cfg, split="test",
                       device=device, dtype=dtype, allow_test=False)


def test_informative_mask_frozen(data) -> None:
    mask = data[7]
    assert len(mask["mask"]) == 20
    assert mask["mask"][0] == 1


def test_crps_single_gaussian_matches_analytic() -> None:
    """For a single Gaussian component the mixture CRPS must equal the Gaussian formula."""
    y = torch.tensor([0.3, -1.2])
    log_pi = torch.log(torch.tensor([[1.0 - 1e-12, 1e-12]]))
    mu = torch.tensor([[0.0, 0.0]])
    log_scale = torch.tensor([[0.0, 5.0]])
    got = mixture_crps(log_pi, mu, log_scale, y)
    z = y
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    expected = z * (2 * cdf - 1) + 2 * phi - 1.0 / math.sqrt(math.pi)
    assert torch.allclose(got, expected, atol=1e-6)


def test_crps_matches_monte_carlo_mixture() -> None:
    torch.manual_seed(0)
    log_pi = torch.log(torch.tensor([[0.3, 0.7]]))
    mu = torch.tensor([[-1.0, 0.8]])
    log_scale = torch.log(torch.tensor([[0.5, 1.2]]))
    y = torch.tensor([0.1])
    closed = float(mixture_crps(log_pi, mu, log_scale, y))
    n = 400000
    comp = torch.rand(n, generator=torch.Generator().manual_seed(1)) < 0.3
    scale = torch.where(comp, torch.tensor(0.5), torch.tensor(1.2))
    loc = torch.where(comp, torch.tensor(-1.0), torch.tensor(0.8))
    samples = loc + scale * torch.randn(n, generator=torch.Generator().manual_seed(2))
    empirical = float((samples - 0.1).abs().mean() - 0.5 * (samples[:200000]
                                                           - samples[200000:]).abs().mean())
    assert abs(closed - empirical) < 1e-2, (closed, empirical)


def test_mixture_nll_matches_teacher_log_prob(teacher) -> None:
    c = torch.randn(5, 5, generator=torch.Generator().manual_seed(0))
    target = torch.randint(0, 5, (5,))
    y = torch.randn(5, generator=torch.Generator().manual_seed(1))
    log_pi, mu, log_scale = teacher(c, target)
    got = mixture_nll(log_pi, mu, log_scale, y)
    ref = -teacher_log_prob(teacher, c, target, y)
    assert torch.allclose(got, ref, atol=1e-12)


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return (m35_data["cfg"], m35_data["splits"], m35_data["oracle"], m35_data["schedule"],
            m35_teacher, m35_data["device"], m35_data["dtype"], m35_data["mask"])
