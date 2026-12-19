"""Shared CLI helpers for the numbered pipeline scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from reqstack.utils.config import load_config  # noqa: E402
from reqstack.utils.logging import get_logger  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set seed=7 base_models.train.epochs=3")
    return p


def load(args):
    cfg = load_config(args.config, overrides=args.set)
    get_logger("reqstack", log_file=str(Path(cfg.paths.output_dir) / cfg.experiment_name / "pipeline.log"))
    return cfg
