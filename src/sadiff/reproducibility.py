"""Reproducibility utilities: seeding, git state, run directories and manifests."""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np
import torch

from .config import config_hash, snapshot_config

PathLike = Union[str, Path]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {"float32": torch.float32, "float64": torch.float64}
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name!r}")
    return mapping[name]


def git_state(repo_root: PathLike, max_dirty_paths: int = 40) -> Dict[str, Any]:
    """Return commit / dirty / branch / dirty paths; never raises."""
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_root), *args], stderr=subprocess.DEVNULL
            ).decode("utf-8", "replace").strip()
        except Exception:
            return ""

    dirty_output = _run(["status", "--porcelain"])
    dirty_paths = [line.strip() for line in dirty_output.splitlines() if line.strip()][:max_dirty_paths]
    return {
        "commit": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": "yes" if dirty_output else "no",
        "dirty_paths": dirty_paths,
    }


def environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


def write_json(path: PathLike, obj: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=_json_default)
    return path


def append_jsonl(path: PathLike, obj: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")


def load_json(path: PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


def make_run_id(config: Mapping[str, Any], seed: int, tag: str = "") -> str:
    name = str(config.get("run", {}).get("name", "run"))
    digest = config_hash(config)[:8]
    suffix = f"_{tag}" if tag else ""
    return f"{name}_s{int(seed)}_{digest}{suffix}"


@dataclass
class RunContext:
    """Per-run artifact directory holding config snapshot, git state and manifest."""

    cfg: Mapping[str, Any]
    seed: int
    run_dir: Path
    repo_root: Optional[Path] = None
    tag: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)
    _start: float = field(default_factory=time.time)

    @classmethod
    def create(
        cls,
        cfg: Mapping[str, Any],
        seed: int,
        artifacts_dir: PathLike = "artifacts",
        repo_root: Optional[PathLike] = None,
        tag: str = "",
    ) -> "RunContext":
        run_id = make_run_id(cfg, seed, tag)
        run_dir = Path(artifacts_dir) / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if repo_root is not None:
            repo = Path(repo_root)
        else:
            # file: <repo>/phase2/src/sadiff/reproducibility.py -> parents[3] == <repo>
            repo = Path(__file__).resolve().parents[3]
        ctx = cls(cfg=cfg, seed=int(seed), run_dir=run_dir, repo_root=repo, tag=tag)
        ctx._write_manifest()
        return ctx

    def _write_manifest(self) -> None:
        snapshot_config(self.cfg, self.run_dir / "config.yaml")
        h = config_hash(self.cfg)
        (self.run_dir / "config_hash.txt").write_text(h, encoding="utf-8")
        state = git_state(self.repo_root) if self.repo_root is not None else {}
        (self.run_dir / "git_commit.txt").write_text(
            f"commit={state.get('commit', '')}\nbranch={state.get('branch', '')}\ndirty={state.get('dirty', '')}\n",
            encoding="utf-8",
        )
        self.manifest = {
            "run_id": self.run_dir.name,
            "tag": self.tag,
            "seed": self.seed,
            "config_hash": h,
            "config_path": str(self.cfg.get("_config_path", "")),
            "git": state,
            "environment": environment_info(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_dir": str(self.run_dir),
        }
        write_json(self.run_dir / "manifest.json", self.manifest)

    def log_path(self) -> Path:
        return self.run_dir / "train_log.jsonl"

    def save_checkpoint(self, state: Mapping[str, Any], filename: str = "checkpoint.pt") -> Path:
        payload = dict(state)
        payload.setdefault("config_hash", self.manifest.get("config_hash"))
        payload.setdefault("git", self.manifest.get("git"))
        payload.setdefault("seed", self.seed)
        payload.setdefault("run_id", self.run_dir.name)
        path = self.run_dir / filename
        torch.save(payload, path)
        return path

    def write_metrics(self, name: str, metrics: Mapping[str, Any]) -> Path:
        return write_json(self.run_dir / f"{name}.json", metrics)

    def finish(self) -> None:
        self.manifest["duration_sec"] = round(time.time() - self._start, 2)
        self.manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_json(self.run_dir / "manifest.json", self.manifest)

    def __enter__(self) -> "RunContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish()
