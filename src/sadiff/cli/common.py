"""Shared CLI helpers for the M0-M3 entry points."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..config import config_hash, load_config, parse_cli_overrides
from ..log_utils import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / default_config))
    parser.add_argument("--families", nargs="*", default=None,
                        help="DGP families to run (default: config data.families)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="experiment seeds (default: config run.seeds)")
    parser.add_argument("--device", default=None, help="override run.device")
    parser.add_argument("--set", dest="overrides", action="append", default=None,
                        help="config override, e.g. --set teacher.steps=100")
    return parser


def prepare(args: argparse.Namespace) -> Tuple[Dict[str, Any], logging.Logger]:
    """Load config (with CLI overrides), chdir to project root, set up logging."""
    cfg = load_config(Path(args.config), parse_cli_overrides(args.overrides))
    os.chdir(PROJECT_ROOT)
    log_path = Path(cfg["run"]["reports_dir"]) / "logs" / f"{cfg['run']['name']}.log"
    logger = get_logger(log_path)
    logger.info("config=%s", args.config)
    logger.info("config_hash=%s", config_hash(cfg))
    if getattr(args, "device", None):
        cfg["run"]["device"] = args.device
    return cfg, logger
