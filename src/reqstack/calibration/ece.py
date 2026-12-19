"""Calibration metrics (Sec. 3.6.7, Table 10 "ECE" column).

ECE = sum_b (|B_b| / N) * | acc(B_b) - conf(B_b) |   with equal-width confidence bins.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def reliability_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Dict[str, np.ndarray]:
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    acc = np.bincount(idx, weights=correct, minlength=n_bins) / np.maximum(counts, 1)
    avg_conf = np.bincount(idx, weights=conf, minlength=n_bins) / np.maximum(counts, 1)
    return {"edges": edges, "counts": counts, "accuracy": acc, "confidence": avg_conf}


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    b = reliability_bins(probs, y_true, n_bins)
    w = b["counts"] / max(1.0, b["counts"].sum())
    return float(np.sum(w * np.abs(b["accuracy"] - b["confidence"])))


def maximum_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    b = reliability_bins(probs, y_true, n_bins)
    mask = b["counts"] > 0
    return float(np.max(np.abs(b["accuracy"][mask] - b["confidence"][mask]))) if mask.any() else 0.0


def classwise_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Average one-vs-rest ECE over classes (stricter than top-label ECE)."""
    C = probs.shape[1]
    total = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for c in range(C):
        p = probs[:, c]
        t = (y_true == c).astype(float)
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
        cnt = np.bincount(idx, minlength=n_bins).astype(float)
        acc = np.bincount(idx, weights=t, minlength=n_bins) / np.maximum(cnt, 1)
        cf = np.bincount(idx, weights=p, minlength=n_bins) / np.maximum(cnt, 1)
        total += np.sum(cnt / len(p) * np.abs(acc - cf))
    return float(total / C)
