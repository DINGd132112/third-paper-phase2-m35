"""Configuration loading / merging / hashing / validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from sadiff.config import (
    canonical_json,
    config_hash,
    deep_merge,
    get,
    load_config,
    parse_cli_overrides,
    snapshot_config,
    validate_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_base_config_loads_and_validates() -> None:
    cfg = load_config(CONFIG_DIR / "base.yaml")
    assert cfg["data"]["n_nodes"] == 5
    assert cfg["data"]["family"] == "gaussian"
    assert cfg["data"]["splits"]["train"]["n"] == 12000
    assert cfg["schedule"]["n_levels"] == 20
    validate_config(cfg)


def test_defaults_merge_keeps_base_values() -> None:
    cfg = load_config(CONFIG_DIR / "m0_foundation.yaml")
    assert cfg["run"]["name"] == "m0_foundation"
    # inherited from base
    assert cfg["data"]["splits"]["train"]["seed_base"] == 10001
    assert cfg["teacher"]["steps"] == 2000
    # overridden locally
    assert cfg["m0"]["n_grid"] == 64


def test_cli_overrides() -> None:
    overrides = parse_cli_overrides(["data.family=mixture", "run.seed=3", "teacher.steps=10"])
    assert overrides == {"data": {"family": "mixture"}, "run": {"seed": 3}, "teacher": {"steps": 10}}
    cfg = load_config(CONFIG_DIR / "base.yaml", overrides)
    assert cfg["data"]["family"] == "mixture"
    assert cfg["teacher"]["steps"] == 10


def test_hash_is_deterministic_and_sensitive() -> None:
    cfg = load_config(CONFIG_DIR / "base.yaml")
    h1 = config_hash(cfg)
    h2 = config_hash(load_config(CONFIG_DIR / "base.yaml"))
    assert h1 == h2
    changed = deep_merge(cfg, {"data": {"family": "mixture"}})
    assert config_hash(changed) != h1
    # metadata keys are excluded from the hash
    with_meta = deep_merge(cfg, {"_config_path": "x"})
    assert config_hash(with_meta) == h1


def test_canonical_json_is_sorted() -> None:
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_invalid_family_rejected() -> None:
    cfg = load_config(CONFIG_DIR / "base.yaml")
    bad = deep_merge(cfg, {"data": {"family": "gamma"}})
    with pytest.raises(ValueError):
        validate_config(bad)


def test_duplicate_split_seed_rejected() -> None:
    cfg = load_config(CONFIG_DIR / "base.yaml")
    bad = deep_merge(cfg, {"data": {"splits": {"val": {"seed_base": 10001}}}})
    with pytest.raises(ValueError):
        validate_config(bad)


def test_snapshot_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "m0_foundation.yaml")
    out = snapshot_config(cfg, tmp_path / "config.yaml")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "m0_foundation" in text
    assert "_config_path" not in text
    assert get(cfg, "data.splits.train.n") == 12000
