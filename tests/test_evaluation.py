"""Evaluation pipeline tests: informative levels, oracle self-consistency, density eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sadiff.config import load_config
from sadiff.data.dgp import DGPParams, SyntheticDGP
from sadiff.data.oracle import Oracle
from sadiff.data.splits import build_splits
from sadiff.evaluation.evaluate import (
    compute_informative_levels,
    evaluate_jacobians,
    evaluate_teacher_density,
)
from sadiff.evaluation.providers import OracleProvider
from sadiff.models.mdn import MDN
from sadiff.models.schedule import VPSchedule

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
TINY = {
    "run": {"device": "cpu", "dtype": "float64"},
    "data": {
        "family": "gaussian",
        "splits": {
            "burn_in": 30,
            "train": {"n": 500},
            "cal": {"n": 150},
            "val": {"n": 200},
            "test": {"n": 150},
        },
    },
    "eval": {"n_samples": 96, "n_probe": 48, "seed": 123},
}


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(CONFIG_DIR / "base.yaml", TINY)
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    splits = build_splits(dgp, cfg["data"], seed=0)
    oracle = Oracle(dgp, splits.standardizer, dtype=torch.float64, device=torch.device("cpu"))
    schedule = VPSchedule.from_config(cfg)
    return cfg, splits, oracle, schedule


def test_informative_levels(setup) -> None:
    cfg, splits, oracle, schedule = setup
    info = compute_informative_levels(oracle, splits, schedule, cfg)
    assert info["split"] == "val"
    assert len(info["level_rms"]) == schedule.n_levels
    assert len(info["mask"]) == schedule.n_levels
    assert np.isfinite(info["level_rms"]).all()
    assert info["level_rms"][0] > info["level_rms"][-1]      # sensitivity decays with noise
    assert info["mask"][0] == 1
    for level, value in enumerate(info["level_rms"]):
        assert info["mask"][level] == int(value >= info["threshold"])


def test_oracle_provider_self_evaluation(setup) -> None:
    cfg, splits, oracle, schedule = setup
    info = compute_informative_levels(oracle, splits, schedule, cfg)
    provider = OracleProvider(oracle)
    metrics = evaluate_jacobians(
        provider, oracle, splits, schedule, cfg, "val",
        informative_mask=info["mask"], provider_device=torch.device("cpu"), provider_dtype=torch.float64,
    )
    overall = metrics["overall"]
    assert overall["cross_pearson"] > 0.9999
    assert overall["cross_nrmse"] < 1e-6
    assert abs(overall["cross_energy"] - 1.0) < 1e-6
    assert metrics["detection"]["auroc"] == 1.0
    assert metrics["split"] == "val"
    assert len(metrics["per_level"]) == schedule.n_levels
    assert metrics["informative_levels"] == info["informative_levels"]


def test_evaluate_teacher_density(setup) -> None:
    cfg, splits, oracle, _ = setup
    torch.manual_seed(0)
    model = MDN(n_nodes=5, n_components=3, hidden=(16, 16)).to(torch.float64)
    metrics = evaluate_teacher_density(model, oracle, splits, cfg, "val", torch.device("cpu"), torch.float64)
    assert np.isfinite(metrics["nll_teacher"])
    assert np.isfinite(metrics["nll_oracle"])
    assert abs(metrics["nll_gap"] - (metrics["nll_teacher"] - metrics["nll_oracle"])) < 1e-9
    assert metrics["split"] == "val"
