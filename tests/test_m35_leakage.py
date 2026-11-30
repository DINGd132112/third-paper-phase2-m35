"""M3.5 leakage tests: training paths never sample Test; Test Guard and Oracle usage are isolated."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sadiff.data.splits import SplitData
from sadiff.trainers import DiffusionTrainer, TeacherTrainer


def test_training_never_samples_test(monkeypatch, data) -> None:
    cfg, splits, teacher_fixture, device, dtype = data
    calls = []
    original_batch = SplitData.sample_batch
    original_conditions = SplitData.sample_conditions

    def guarded_batch(self, split, *args, **kwargs):
        calls.append(("sample_batch", split))
        assert split != "test"
        return original_batch(self, split, *args, **kwargs)

    def guarded_conditions(self, split, *args, **kwargs):
        calls.append(("sample_conditions", split))
        assert split != "test"
        return original_conditions(self, split, *args, **kwargs)

    monkeypatch.setattr(SplitData, "sample_batch", guarded_batch)
    monkeypatch.setattr(SplitData, "sample_conditions", guarded_conditions)
    torch.manual_seed(0)
    teacher = TeacherTrainer(cfg, splits, seed=0, device=device, dtype=dtype)
    teacher.fit()
    torch.manual_seed(0)
    student = DiffusionTrainer(cfg, splits, seed=0, device=device, dtype=dtype)
    student.fit()
    splits_used = {split for _, split in calls}
    assert "test" not in splits_used
    assert "train" in splits_used and "val" in splits_used


def test_split_sampler_refuses_test_by_default() -> None:
    with pytest.raises(PermissionError):
        # the guard is evaluated before any data access
        SplitData._check_split_allowed("test", allow_test=False)


def test_runner_evaluation_is_explicit_about_test() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert "allow_test=True" in source
    assert 'split="test"' in source


def test_oracle_jacobian_target_only_used_by_arm_B() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert source.count("OracleJacobianTarget(oracle)") == 1
    # Non-oracle arms C/D1 use the frozen teacher target instead
    assert "TeacherJacobianTarget(teacher)" in source

@pytest.fixture()
def data(m35_data, m35_teacher):
    return (m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"])