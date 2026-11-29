"""Logging helper: console + optional file handler."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


def get_logger(log_path: Optional[PathLike] = None, name: str = "sadiff") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8", mode="w")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger
