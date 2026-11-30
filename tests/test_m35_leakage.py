"""M3.5 leakage tests: training paths never sample Test; Test Guard and Oracle usage are isolated."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from sadiff.config import deep_merge
from sadiff.data.splits import SplitData
from sadiff.trainers import (
    AnchorResidualTrainer,
    ConditionedDiffusionTrainer,
    DiffusionTrainer,
    DistillationTrainer,
    MDNInitTrainer,
    TeacherTrainer,
)


def _guard(monkeypatch, calls):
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


def test_training_never_samples_test(monkeypatch, data) -> None:
    cfg, splits, teacher_fixture, device, dtype = data
    calls = []
    _guard(monkeypatch, calls)
    torch.manual_seed(0)
    teacher = TeacherTrainer(cfg, splits, seed=0, device=device, dtype=dtype)
    teacher.fit()
    torch.manual_seed(0)
    student = DiffusionTrainer(cfg, splits, seed=0, device=device, dtype=dtype)
    student.fit()
    splits_used = {split for _, split in calls}
    assert "test" not in splits_used
    assert "train" in splits_used and "val" in splits_used


def test_new_m35_trainers_never_sample_test(monkeypatch, data) -> None:
    cfg, splits, teacher_fixture, device, dtype = data
    cfg = deep_merge(cfg, {"teacher": {"steps": 4, "eval_every": 2},
                            "diffusion": {"steps": 4, "eval_every": 2}})
    calls = []
    _guard(monkeypatch, calls)
    torch.manual_seed(0)
    trainers = [
        AnchorResidualTrainer(cfg, splits, seed=0, device=device, dtype=dtype,
                              anchor_mdn=copy.deepcopy(teacher_fixture)),
        ConditionedDiffusionTrainer(cfg, splits, seed=0, device=device, dtype=dtype,
                                    mdn=copy.deepcopy(teacher_fixture)),
        DistillationTrainer(cfg, splits, seed=0, device=device, dtype=dtype,
                            teacher_mdn=copy.deepcopy(teacher_fixture), beta=1.0),
        MDNInitTrainer(cfg, splits, seed=0, device=device, dtype=dtype,
                       mdn=copy.deepcopy(teacher_fixture)),
    ]
    for trainer in trainers:
        trainer.fit()
    splits_used = {split for _, split in calls}
    assert "test" not in splits_used
    assert "train" in splits_used and "val" in splits_used


def test_split_sampler_refuses_test_by_default() -> None:
    with pytest.raises(PermissionError):
        SplitData._check_split_allowed("test", allow_test=False)


def test_runner_evaluation_is_explicit_about_test() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert "allow_test=True" in source
    assert 'split="test"' in source
    # evaluation wrapper defaults must be non-test
    hybrid_source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "evaluation"
                     / "evaluate_hybrid.py").read_text(encoding="utf-8")
    assert 'split: str = "val"' in hybrid_source
    assert "allow_test: bool = False" in hybrid_source


def test_oracle_jacobian_target_only_used_by_arm_B() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert source.count("OracleJacobianTarget(oracle)") == 1
    assert "TeacherJacobianTarget(teacher)" in source


def test_teacher_is_copied_before_mutating_ablations() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert source.count("copy.deepcopy(teacher)") >= 2
    assert "anchor_copy = copy.deepcopy(teacher)" in source


def test_runner_level_teacher_isolation(data, tmp_path) -> None:
    """Behavioural runner test: running E and A2 must not modify the saved D0 teacher checkpoint."""
    from sadiff.config import deep_merge
    from sadiff.experiments.m35_configs import apply_smoke_overrides
    from sadiff.experiments.m35_runner import M35Runner

    cfg, splits, teacher_fixture, device, dtype = data
    cfg = apply_smoke_overrides(cfg)
    cfg = deep_merge(cfg, {
        "run": {"seeds": [0], "device": "cpu", "dtype": "float64",
                "reports_dir": str(tmp_path / "reports")},
        "data": {"family": "gaussian", "families": ["gaussian"]},
        "m35": {"run_root": str(tmp_path / "runs"), "seeds": [0], "lambda_j": 0.03,
                "anchor": {"joint_finetune_steps": 5}},
        "teacher": {"steps": 8, "eval_every": 4, "n_eval_batches": 2},
        "diffusion": {"steps": 8, "eval_every": 4, "n_eval_batches": 2},
    })
    runner = M35Runner(cfg, device=device, dtype=dtype, resume=True, force=False, smoke=True)
    first = runner.run(methods=["D0"], dgps=["gaussian"], seeds=[0])
    assert first["completed"] + first["skipped"] == 1
    d0_path = runner.run_dir("D0", "gaussian", 0) / "checkpoint.pt"
    before = d0_path.read_bytes()
    second = runner.run(methods=["E", "A2"], dgps=["gaussian"], seeds=[0])
    assert second["completed"] == 2, second
    after = d0_path.read_bytes()
    assert before == after, "A2 training must not modify the D0 teacher checkpoint"


@pytest.fixture()
def data(m35_data, m35_teacher):
    return (m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"])
