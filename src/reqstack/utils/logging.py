"""Logging helper shared by every module and script.

All ``reqstack.*`` loggers propagate to the package root logger ``reqstack``, which owns
the console handler and (optionally) a file handler, so one call to
``get_logger("reqstack", log_file=...)`` captures the whole pipeline in one log file.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
ROOT = "reqstack"


def _configure_root(level: int) -> logging.Logger:
    root = logging.getLogger(ROOT)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(_FMT, datefmt="%H:%M:%S"))
        root.addHandler(h)
    root.setLevel(level)
    root.propagate = False
    return root


def get_logger(name: str = ROOT, log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    root = _configure_root(level)
    if log_file:
        path = str(Path(log_file).resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == path for h in root.handlers):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(path)
            fh.setFormatter(logging.Formatter(_FMT))
            root.addHandler(fh)
    if name == ROOT:
        return root
    logger = logging.getLogger(name if name.startswith(ROOT) else f"{ROOT}.{name}")
    logger.propagate = True
    return logger
