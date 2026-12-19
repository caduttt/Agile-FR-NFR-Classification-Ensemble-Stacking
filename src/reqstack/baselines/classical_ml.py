"""Conventional machine-learning baselines (Sec. 2.2; compared in Sec. 4).

TF-IDF (word 1-2 grams + char 2-5 grams) features with:
    Logistic Regression, Linear SVM (Platt-calibrated), Multinomial / Complement Naive Bayes,
    Random Forest, Decision Tree, k-NN, and a classical Stacking ensemble
    (LR + SVM + NB -> LR meta-learner), i.e. a non-transformer "existing ensemble method".
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from reqstack.evaluation.metrics import compute_metrics
from reqstack.utils.logging import get_logger

log = get_logger(__name__)


def tfidf_features(char: bool = True) -> FeatureUnion:
    parts = [("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words=None))]
    if char:
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)))
    return FeatureUnion(parts)


def _svm(seed: int):
    return CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=seed), cv=3)


CLASSICAL_MODELS = {
    "logistic_regression": lambda seed: LogisticRegression(C=8.0, max_iter=4000, class_weight="balanced"),
    "linear_svm": _svm,
    "multinomial_nb": lambda seed: MultinomialNB(alpha=0.1),
    "complement_nb": lambda seed: ComplementNB(alpha=0.3),
    "random_forest": lambda seed: RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    "decision_tree": lambda seed: DecisionTreeClassifier(class_weight="balanced", random_state=seed),
    "knn": lambda seed: KNeighborsClassifier(n_neighbors=7, weights="distance", metric="cosine"),
    "soft_voting": lambda seed: VotingClassifier(
        [("lr", LogisticRegression(C=8.0, max_iter=4000, class_weight="balanced")), ("svm", _svm(seed)), ("nb", ComplementNB(alpha=0.3))],
        voting="soft",
    ),
    "classical_stacking": lambda seed: StackingClassifier(
        [("lr", LogisticRegression(C=8.0, max_iter=4000, class_weight="balanced")), ("svm", _svm(seed)), ("nb", ComplementNB(alpha=0.3))],
        final_estimator=LogisticRegression(max_iter=4000), stack_method="predict_proba", cv=5,
    ),
}

# Models whose input must be non-negative counts (no char features needed but TF-IDF is fine).
_NB = {"multinomial_nb", "complement_nb"}


def build_classical_pipeline(name: str, seed: int = 42) -> Pipeline:
    if name not in CLASSICAL_MODELS:
        raise KeyError(f"{name} not in {list(CLASSICAL_MODELS)}")
    return Pipeline([("tfidf", tfidf_features(char=name not in _NB)), ("clf", CLASSICAL_MODELS[name](seed))])


def _proba_full(pipe: Pipeline, X: Sequence[str], n_classes: int) -> np.ndarray:
    p = pipe.predict_proba(X)
    classes = pipe.classes_
    if p.shape[1] == n_classes:
        return p
    full = np.zeros((len(X), n_classes))
    full[:, classes] = p
    return full


def run_classical_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    n_classes: int = 8,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Fit each baseline on ``train_df`` and evaluate on ``test_df``."""
    out: Dict[str, Dict] = {}
    for name in models or list(CLASSICAL_MODELS):
        log.info("Training classical baseline: %s", name)
        pipe = build_classical_pipeline(name, seed)
        pipe.fit(train_df["text"].tolist(), train_df["label_id"].values)
        P = _proba_full(pipe, test_df["text"].tolist(), n_classes)
        out[name] = {"metrics": compute_metrics(test_df["label_id"].values, P), "probs": P, "model": pipe}
    return out
