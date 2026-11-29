"""Teacher trainer tests (M1): convergence smoke, validation selection, Jacobian-aware path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sadiff.config import deep_merge, load_config
from sadiff.data.dgp import DGPParams, SyntheticDGP
from sadiff.data.splits import build_splits
from sadiff.models.schedule import VPSchedule
from sadiff.trainers.teacher import TeacherTrainer

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
TINY = {
    "run": {"device": "cpu", "dtype": "float64"},
    "data": {
        "splits": {
            "burn_in": 30,
            "train": {"n": 900},
            "cal": {"n": 200},
            "val": {"n": 200},
            "test": {"n": 200},
        }
    },
    "teacher": {
        "steps": 60,
        "eval_every": 15,
        "batch_size": 64,
        "n_eval_batches": 2,
        "eval_batch_size": 64,
        "hidden": [32, 32],
        "log_scale_min": -8.0,
        "log_scale_max": 3.0,
    },
    "eval": {"n_samples": 64, "n_probe": 32},
}


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(CONFIG_DIR / "base.yaml", TINY)
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    splits = build_splits(dgp, cfg["data"], seed=0)
    return cfg, splits


def test_trainer_fit_and_selection(setup) -> None:
    cfg, splits = setup
    device = torch.device("cpu")
    trainer = TeacherTrainer(cfg, splits, seed=0, device=device, dtype=torch.float64)
    result = trainer.fit()
    assert len(result.history) == 4
    assert np.isfinite(result.best_val)
    assert result.best_step in (15, 30, 45, 60)
    # best_val must equal the minimum recorded validation objective
    assert abs(result.best_val - min(row["val_total"] for row in result.history)) < 1e-12
    assert result.state_dict is not None
    assert not result.model.training


def test_trainer_jacobian_aware_path(setup) -> None:
    cfg, splits = setup
    device = torch.device("cpu")

    def zero_target(u, c, target, alpha, sigma):
        return torch.zeros(c.shape[0], c.shape[1], dtype=c.dtype)

    trainer = TeacherTrainer(
        cfg, splits, seed=1, device=device, dtype=torch.float64,
        jacobian_target=zero_target, lambda_j=0.1,
    )
    result = trainer.fit()
    assert len(result.history) == 4
    assert np.isfinite(result.best_val)


def test_validation_batches_fixed(setup) -> None:
    cfg, splits = setup
    device = torch.device("cpu")
    trainer = TeacherTrainer(cfg, splits, seed=2, device=device, dtype=torch.float64)
    first = [batch["y"].clone() for batch in trainer.val_batches]
    second = [batch["y"].clone() for batch in trainer.val_batches]
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b)
