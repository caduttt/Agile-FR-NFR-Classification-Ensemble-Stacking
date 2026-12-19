"""Non-learned and classical fusion strategies compared against the hybrid meta-model.

Table 3 / Table 12 / Sec. 3.5:
    * Majority voting        - hard labels, equal votes, ties broken by summed probability.
    * Probability averaging  - P_avg = (1/4) sum_m P_m       (the "simple average fusion" ablation)
    * Weighted averaging     - static per-model weights (e.g. validation macro-F1).
    * Max-confidence         - pick the single most confident model per instance.
    * Confidence-weighted    - per-instance weights proportional to each model's max-prob
                               (a training-free analogue of the confidence-aware fusion).
    * Logistic stacking      - Wolpert-style stacking with a multinomial logistic regression
                               meta-learner (the classical "existing ensemble" baseline).

All functions take a stacked tensor ``P`` of shape (N, M, C) and return (N, C) probabilities.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression


def _normalize(P: np.ndarray) -> np.ndarray:
    return P / P.sum(-1, keepdims=True).clip(min=1e-12)


def majority_vote(P: np.ndarray) -> np.ndarray:
    N, M, C = P.shape
    votes = np.zeros((N, C))
    hard = P.argmax(-1)
    for m in range(M):
        votes[np.arange(N), hard[:, m]] += 1.0
    tiebreak = P.sum(1) * 1e-3  # tiny contribution resolves ties deterministically
    out = votes + tiebreak
    return _normalize(out)


def probability_average(P: np.ndarray) -> np.ndarray:
    return P.mean(1)


def weighted_average(P: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return _normalize(np.einsum("nmc,m->nc", P, w))


def max_confidence_selection(P: np.ndarray) -> np.ndarray:
    best = P.max(-1).argmax(1)
    return P[np.arange(P.shape[0]), best]


def confidence_weighted_average(P: np.ndarray, power: float = 2.0) -> np.ndarray:
    conf = P.max(-1) ** power  # (N, M)
    w = conf / conf.sum(1, keepdims=True)
    return _normalize(np.einsum("nmc,nm->nc", P, w))


class LogisticStacker:
    """Classical stacking: multinomial LR on the concatenated probability vector (or its logs)."""

    def __init__(self, C: float = 1.0, use_log: bool = False, class_weight: Optional[str] = "balanced") -> None:
        self.use_log = use_log
        self.clf = LogisticRegression(C=C, max_iter=5000, class_weight=class_weight)

    def _feat(self, P: np.ndarray) -> np.ndarray:
        X = P.reshape(P.shape[0], -1)
        return np.log(np.clip(X, 1e-6, 1.0)) if self.use_log else X

    def fit(self, P: np.ndarray, y: np.ndarray) -> "LogisticStacker":
        self.clf.fit(self._feat(P), y)
        self.n_classes_ = P.shape[-1]
        return self

    def predict_proba(self, P: np.ndarray) -> np.ndarray:
        proba = self.clf.predict_proba(self._feat(P))
        if proba.shape[1] == self.n_classes_:
            return proba
        full = np.zeros((proba.shape[0], self.n_classes_))
        full[:, self.clf.classes_] = proba
        return full


FUSION_BASELINES: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "majority_vote": majority_vote,
    "probability_average": probability_average,
    "max_confidence": max_confidence_selection,
    "confidence_weighted_average": confidence_weighted_average,
}
