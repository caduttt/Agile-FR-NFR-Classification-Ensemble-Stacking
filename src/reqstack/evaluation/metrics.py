"""Evaluation metrics (Sec. 4): accuracy, precision, recall, F1 (macro & weighted),
ROC-AUC (one-vs-rest), log loss, ECE, confusion matrices, plus FR/NFR binary view and
minority-NFR recall used in the augmentation analysis (Fig. 4).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from reqstack.calibration.ece import expected_calibration_error, maximum_calibration_error
from reqstack.data.labels import LABEL2ID, LABELS


def _safe_auc(y: np.ndarray, P: np.ndarray, labels: List[int]) -> float:
    present = np.unique(y)
    if len(present) < 2:
        return float("nan")
    try:
        if len(present) == P.shape[1]:
            return float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=labels))
        # Some classes absent from y (tiny splits): average OvR AUC over present classes.
        aucs = [roc_auc_score((y == c).astype(int), P[:, c]) for c in present]
        return float(np.mean(aucs))
    except ValueError:
        return float("nan")


def compute_metrics(
    y_true: Sequence[int],
    probs: np.ndarray,
    label_names: Sequence[str] = LABELS,
    n_bins: int = 15,
    prefix: str = "",
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    P = np.asarray(probs, dtype=float)
    P = P / P.sum(1, keepdims=True)
    yhat = P.argmax(1)
    labels = list(range(P.shape[1]))
    p_ma, r_ma, f_ma, _ = precision_recall_fscore_support(y, yhat, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y, yhat, labels=labels, average="weighted", zero_division=0)
    out = {
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "macro_precision": p_ma,
        "macro_recall": r_ma,
        "macro_f1": f_ma,
        "weighted_precision": p_w,
        "weighted_recall": r_w,
        "weighted_f1": f_w,
        "roc_auc": _safe_auc(y, P, labels),
        "log_loss": log_loss(y, np.clip(P, 1e-12, 1), labels=labels),
        "ece": expected_calibration_error(P, y, n_bins),
        "mce": maximum_calibration_error(P, y, n_bins),
        "brier": float(np.mean(np.sum((P - np.eye(P.shape[1])[y]) ** 2, axis=1))),
        "mcc": matthews_corrcoef(y, yhat),
        "cohen_kappa": cohen_kappa_score(y, yhat),
    }
    # FR vs NFR binary view
    fr = LABEL2ID.get("FR", 0)
    yb, pb = (y != fr).astype(int), (yhat != fr).astype(int)
    out["binary_accuracy"] = accuracy_score(yb, pb)
    out["binary_f1_nfr"] = f1_score(yb, pb, zero_division=0)
    # Minority (NFR) recall: macro recall over NFR classes only
    nfr = [c for c in labels if c != fr]
    _, r_cls, _, _ = precision_recall_fscore_support(y, yhat, labels=nfr, average=None, zero_division=0)
    out["minority_nfr_recall"] = float(np.mean(r_cls))
    return {prefix + k: float(v) for k, v in out.items()}


def per_class_report(y_true: Sequence[int], probs_or_pred: np.ndarray, label_names: Sequence[str] = LABELS) -> pd.DataFrame:
    """Table 11: support, precision, recall, F1 per class."""
    arr = np.asarray(probs_or_pred)
    yhat = arr.argmax(1) if arr.ndim == 2 else arr
    labels = list(range(len(label_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, yhat, labels=labels, average=None, zero_division=0)
    return pd.DataFrame(
        {"Class": list(label_names), "Support": s, "Precision": p, "Recall": r, "F1-score": f}
    ).round(3)


def confusion(y_true: Sequence[int], probs_or_pred: np.ndarray, n_classes: int = len(LABELS), normalize: Optional[str] = None) -> np.ndarray:
    arr = np.asarray(probs_or_pred)
    yhat = arr.argmax(1) if arr.ndim == 2 else arr
    return confusion_matrix(y_true, yhat, labels=list(range(n_classes)), normalize=normalize)


def top_confusions(cm: np.ndarray, label_names: Sequence[str] = LABELS, k: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                rows.append({"true": label_names[i], "pred": label_names[j], "count": int(cm[i, j])})
    return pd.DataFrame(rows).sort_values("count", ascending=False).head(k).reset_index(drop=True) if rows else pd.DataFrame(columns=["true", "pred", "count"])


PAPER_TABLE10_COLUMNS = ["accuracy", "macro_f1", "weighted_f1", "roc_auc", "log_loss", "ece"]


def metrics_table(results: Dict[str, Dict[str, float]], columns: Sequence[str] = PAPER_TABLE10_COLUMNS) -> pd.DataFrame:
    """Format a {model: metrics} dict like Table 10."""
    df = pd.DataFrame(results).T[list(columns)]
    df.index.name = "Model"
    return df.round(3)
