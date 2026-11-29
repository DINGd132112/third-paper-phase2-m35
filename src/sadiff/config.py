"""YAML configuration loading, merging, validation, hashing and CLI overrides.

The single source of truth for every run is the resolved YAML config. Every run
stores a snapshot and a SHA-256 of the canonical JSON form (see ``config_hash``),
which is also embedded in checkpoints and manifests.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import yaml

PathLike = Union[str, Path]

_REQUIRED_SECTIONS = ("run", "data", "schedule", "teacher", "diffusion", "eval")
_FAMILIES = ("gaussian", "mixture", "student_t")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins)."""
    out: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: PathLike, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Load a YAML config, resolving an optional ``defaults: <relative path>`` chain."""
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    defaults = cfg.pop("defaults", None)
    if defaults:
        base_path = (path.parent / str(defaults)).resolve()
        base = load_config(base_path)
        cfg = deep_merge(base, cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    cfg["_config_path"] = str(path)
    return cfg


def parse_cli_overrides(items: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Parse ``key.sub=value`` overrides into a nested dict (YAML values)."""
    result: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = result
        parts = dotted.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


def canonical_json(obj: Mapping[str, Any]) -> str:
    def _strip(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): _strip(v) for k, v in value.items() if not str(k).startswith("_")}
        if isinstance(value, (list, tuple)):
            return [_strip(v) for v in value]
        return value

    return json.dumps(_strip(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


def snapshot_config(cfg: Mapping[str, Any], out_path: PathLike) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(_public(cfg), handle, sort_keys=False, allow_unicode=True)
    return out_path


def _public(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(k): v for k, v in cfg.items() if not str(k).startswith("_")}


def get(cfg: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    """Fetch a nested config value with ``a.b.c`` syntax."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Validate required sections and value domains. Raises ``ValueError``."""
    for section in _REQUIRED_SECTIONS:
        if section not in cfg:
            raise ValueError(f"missing config section: {section}")

    data = cfg["data"]
    family = data.get("family", "gaussian")
    if family not in _FAMILIES:
        raise ValueError(f"data.family must be one of {_FAMILIES}, got {family!r}")
    n_nodes = int(data["n_nodes"])
    if n_nodes < 2:
        raise ValueError("data.n_nodes must be >= 2")
    for key in ("sources", "targets", "dependence", "splits"):
        if key not in data:
            raise ValueError(f"missing data.{key}")
    if "edges" not in data["dependence"]:
        raise ValueError("missing data.dependence.edges")
    split_cfg = data["splits"]
    seed_base = {name: int(split_cfg[name]["seed_base"]) for name in ("train", "cal", "val", "test")}
    if len(set(seed_base.values())) != 4:
        raise ValueError(f"split seed bases must be distinct: {seed_base}")
    if int(split_cfg["train"]["n"]) < 100:
        raise ValueError("data.splits.train.n too small")

    schedule = cfg["schedule"]
    if int(schedule["n_levels"]) < 2:
        raise ValueError("schedule.n_levels must be >= 2")

    teacher = cfg["teacher"]
    if int(teacher["n_components"]) < 1:
        raise ValueError("teacher.n_components must be >= 1")

    diffusion = cfg["diffusion"]
    target = diffusion.get("jacobian", {}).get("target", "none")
    if target not in ("none", "oracle", "teacher"):
        raise ValueError(f"diffusion.jacobian.target must be none|oracle|teacher, got {target!r}")
    if target != "none" and int(diffusion["steps"]) < 1:
        raise ValueError("diffusion.steps must be >= 1")

    eval_cfg = cfg["eval"]
    if int(eval_cfg["n_samples"]) < 8:
        raise ValueError("eval.n_samples too small")
