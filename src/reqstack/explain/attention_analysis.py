"""Interpretation of the fusion layer (Sec. 3.6.3.1, Table 5; Sec. 3.6.8, Table 6).

* Diagonal of A        -> a model reinforcing its own evidence.
* Off-diagonal of A    -> cross-model dependency.
* Column mean of A     -> how much the ensemble relies on each base model ("received attention").
* Confidence gates     -> learned instance-level reliability of each model.
* Disagreement buckets -> accuracy of majority vote vs. meta-model when base models disagree.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from reqstack.data.labels import LABELS


def mean_attention(A: np.ndarray) -> np.ndarray:
    """A: (N, M, M) -> (M, M)."""
    return A.mean(0)


def received_attention(A: np.ndarray, model_names: Sequence[str]) -> pd.Series:
    return pd.Series(A.mean(0).mean(0), index=list(model_names), name="received_attention")


def attention_by_class(A: np.ndarray, y: np.ndarray, model_names: Sequence[str], label_names: Sequence[str] = LABELS) -> pd.DataFrame:
    """Rows = true class, columns = base model, value = mean attention received."""
    rows = {}
    for c, name in enumerate(label_names):
        m = y == c
        if m.any():
            rows[name] = A[m].mean(0).mean(0)
    return pd.DataFrame(rows, index=list(model_names)).T


def disagreement_analysis(P_base: np.ndarray, y: np.ndarray, P_meta: np.ndarray) -> pd.DataFrame:
    """Bucket instances by how many distinct labels the M base models predict (Table 6)."""
    hard = P_base.argmax(-1)  # (N, M)
    n_distinct = np.array([len(set(r)) for r in hard])
    vote = np.array([np.bincount(r, minlength=P_base.shape[-1]).argmax() for r in hard])
    avg = P_base.mean(1).argmax(-1)
    meta = P_meta.argmax(-1)
    rows = []
    for k in sorted(set(n_distinct)):
        m = n_distinct == k
        rows.append({
            "distinct_base_predictions": int(k),
            "n": int(m.sum()),
            "majority_vote_acc": float((vote[m] == y[m]).mean()),
            "average_acc": float((avg[m] == y[m]).mean()),
            "meta_model_acc": float((meta[m] == y[m]).mean()),
            "all_base_uncertain_rate": float((P_base[m].max(-1) < 0.5).all(-1).mean()),
        })
    return pd.DataFrame(rows)


def explain_instance(
    text: str, P_base: np.ndarray, details: Dict[str, np.ndarray], model_names: Sequence[str], label_names: Sequence[str] = LABELS
) -> str:
    """Human-readable explanation of one prediction. ``P_base``: (M, C); ``details`` from the meta-model for one row."""
    lines = [f"Requirement: {text}"]
    for m, name in enumerate(model_names):
        c = int(P_base[m].argmax())
        lines.append(f"  {name:<8} -> {label_names[c]:<3} (p={P_base[m, c]:.3f})"
                     + (f"  gate={details['gates'][m]:.2f}" if "gates" in details else ""))
    pred = int(details["probs"].argmax())
    lines.append(f"  Meta-model -> {label_names[pred]} (confidence {details['probs'][pred]:.3f})")
    if "attention" in details:
        recv = details["attention"].mean(0)
        order = np.argsort(-recv)
        lines.append("  Most attended: " + ", ".join(f"{model_names[i]} ({recv[i]:.2f})" for i in order))
    return "\n".join(lines)
