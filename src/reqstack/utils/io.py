"""File-system helpers for artifacts (probabilities, metrics, checkpoints)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NumpyEncoder)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_probs(path: str | Path, probs: np.ndarray, labels: np.ndarray | None = None, **extra: np.ndarray) -> None:
    """Persist a probability matrix (N x C) and optional labels as .npz."""
    ensure_dir(Path(path).parent)
    payload: Dict[str, np.ndarray] = {"probs": probs.astype(np.float32)}
    if labels is not None:
        payload["labels"] = np.asarray(labels, dtype=np.int64)
    payload.update(extra)
    np.savez_compressed(path, **payload)


def load_probs(path: str | Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
