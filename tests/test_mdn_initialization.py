"""M3.5 tests: MDN-based initialization (method H / C2) — compatible parameter transfer only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sadiff.models.mdn_diffusion_init import EncoderConditionedScoreNet, transfer_mdn_encoder
from sadiff.trainers import MDNInitTrainer


def test_transfer_only_compatible_parameters(cfg, teacher) -> None:
    cond_hidden = int(teacher.trunk[0].out_features)
    model = EncoderConditionedScoreNet.from_config(cfg, cond_hidden=cond_hidden)
    head_before = {name: value.clone() for name, value in model.head.state_dict().items()}
    report = transfer_mdn_encoder(teacher, model)
    assert len(report["transferred"]) == 4
    assert report["num_transferred"] > 0
    assert report["ratio"] > 0.0
    # condition encoder now equals first two MDN trunk layers
    assert torch.allclose(model.cond_encoder[0].weight, teacher.trunk[0].weight)
    assert torch.allclose(model.cond_encoder[0].bias, teacher.trunk[0].bias)
    assert torch.allclose(model.cond_encoder[2].weight, teacher.trunk[2].weight)
    # heads are untouched (mixture heads are incompatible and must not be copied)
    for name, value in model.head.state_dict().items():
        assert torch.allclose(head_before[name], value)


def test_transfer_rejects_incompatible_shapes(cfg, teacher) -> None:
    model = EncoderConditionedScoreNet.from_config(cfg, cond_hidden=16)
    with pytest.raises(ValueError):
        transfer_mdn_encoder(teacher, model)


def test_freeze_encoder(cfg, teacher) -> None:
    model = EncoderConditionedScoreNet.from_config(cfg)
    model.freeze_cond_encoder(True)
    assert all(not p.requires_grad for p in model.cond_encoder.parameters())
    assert any(p.requires_grad for p in model.head.parameters())


def test_init_trainer_smoke_and_frozen_encoder(data) -> None:
    cfg, splits, teacher, device, dtype = data
    trainer = MDNInitTrainer(cfg, splits, seed=0, device=device, dtype=dtype, mdn=teacher,
                             transfer=True, freeze_encoder=True)
    report = trainer.transfer_report
    assert report["num_transferred"] > 0
    before = {name: value.clone() for name, value in trainer.model.cond_encoder.state_dict().items()}
    result = trainer.fit()
    assert len(result.history) == 2
    for name, value in trainer.model.cond_encoder.state_dict().items():
        assert torch.allclose(before[name], value), f"frozen encoder parameter {name} changed"


def test_random_init_trainer_does_not_transfer(data) -> None:
    cfg, splits, teacher, device, dtype = data
    trainer = MDNInitTrainer(cfg, splits, seed=0, device=device, dtype=dtype, mdn=teacher,
                             transfer=False)
    assert trainer.transfer_report["num_transferred"] == 0
    assert trainer.transfer_report["ratio"] == 0.0


@pytest.fixture()
def cfg(m35_data):
    return m35_data["cfg"]


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"]
