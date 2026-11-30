"""pytest bootstrap: make ``src`` importable without installation + M3.5 tiny fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Make the test suite order-independent: several M3.5 tests build float64 tensors and
# compare against independent references.  (The frozen M0-M3 test files already set this
# at import time, so this only removes the previous import-order dependency.)
torch.set_default_dtype(torch.float64)

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sadiff.config import load_config  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

TINY_M35 = {
    "run": {"device": "cpu", "dtype": "float64", "seeds": [0]},
    "data": {
        "splits": {
            "burn_in": 20,
            "train": {"n": 400},
            "cal": {"n": 100},
            "val": {"n": 150},
            "test": {"n": 120},
        }
    },
    "teacher": {"steps": 40, "eval_every": 20, "batch_size": 32, "n_eval_batches": 2,
                "eval_batch_size": 32, "hidden": [32, 32]},
    "diffusion": {"steps": 40, "eval_every": 20, "batch_size": 32, "n_eval_batches": 2,
                   "eval_batch_size": 32, "hidden": [32, 32], "sigma_features": 4,
                   "node_embedding": 4, "jacobian": {"target": "none", "lambda_j": 0.0,
                                                     "diag_every": 20}},
    "eval": {"n_samples": 64, "n_probe": 32},
    "m35": {"seeds": [0], "anchor": {"joint_finetune_steps": 20},
            "eval": {"n_dist_samples": 8, "n_pf_samples": 4, "pf_steps": 8,
                     "n_region_samples": 32}},
}


@pytest.fixture(scope="session")
def m35_cfg():
    return load_config(CONFIG_DIR / "base.yaml", TINY_M35)


@pytest.fixture(scope="session")
def m35_data(m35_cfg):
    from sadiff.data import DGPParams, Oracle, SyntheticDGP, build_splits
    from sadiff.evaluation.evaluate import compute_informative_levels
    from sadiff.models.schedule import VPSchedule

    family_cfg = load_config(CONFIG_DIR / "base.yaml", {**TINY_M35, "data": {**TINY_M35["data"],
                                                                          "family": "gaussian"}})
    torch.manual_seed(0)
    dgp = SyntheticDGP(DGPParams.from_config(family_cfg["data"]))
    splits = build_splits(dgp, family_cfg["data"], seed=0)
    device = torch.device("cpu")
    oracle = Oracle(dgp, splits.standardizer, dtype=torch.float64, device=device)
    schedule = VPSchedule.from_config(family_cfg)
    mask = compute_informative_levels(oracle, splits, schedule, family_cfg)
    return {"cfg": family_cfg, "dgp": dgp, "splits": splits, "oracle": oracle,
            "schedule": schedule, "mask": mask, "device": device, "dtype": torch.float64}


@pytest.fixture(scope="function")
def m35_teacher(m35_cfg, m35_data):
    from sadiff.trainers import TeacherTrainer

    cfg = m35_data["cfg"]
    data = m35_data
    trainer = TeacherTrainer(cfg, data["splits"], seed=0, device=data["device"], dtype=data["dtype"])
    result = trainer.fit()
    return result.model
