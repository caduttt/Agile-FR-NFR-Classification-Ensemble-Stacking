"""Statistical significance utilities for thesis-grade comparisons.

* bootstrap_ci            - percentile bootstrap confidence interval for any metric.
* paired_bootstrap_delta  - CI of the metric difference between two systems on the same test set.
* mcnemar_test            - exact / chi-square McNemar test on paired correctness.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import f1_score


def macro_f1(y, yhat) -> float:
    return f1_score(y, yhat, average="macro", zero_division=0)


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, metric: Callable = macro_f1, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric(y_true[idx], y_pred[idx])
    return {"point": float(metric(y_true, y_pred)), "low": float(np.quantile(stats, alpha / 2)), "high": float(np.quantile(stats, 1 - alpha / 2))}


def paired_bootstrap_delta(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, metric: Callable = macro_f1, n_boot: int = 1000, seed: int = 0
) -> Dict[str, float]:
    """Delta = metric(A) - metric(B); p_value = share of resamples where Delta <= 0."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[b] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
    return {
        "delta": float(metric(y_true, pred_a) - metric(y_true, pred_b)),
        "low": float(np.quantile(deltas, 0.025)),
        "high": float(np.quantile(deltas, 0.975)),
        "p_value": float(np.mean(deltas <= 0)),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, exact: bool | None = None) -> Dict[str, float]:
    a_ok = np.asarray(pred_a) == np.asarray(y_true)
    b_ok = np.asarray(pred_b) == np.asarray(y_true)
    n01 = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    n10 = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0}
    if exact is None:
        exact = n < 25
    if exact:
        p = binomtest(min(n01, n10), n, 0.5).pvalue
        return {"n01": n01, "n10": n10, "statistic": float(min(n01, n10)), "p_value": float(p)}
    stat = (abs(n01 - n10) - 1) ** 2 / n
    return {"n01": n01, "n10": n10, "statistic": float(stat), "p_value": float(chi2.sf(stat, 1))}
