"""Construction of the level-1 input (Sec. 3.5, Table 4).

    S_i = [P_BERT^(i) || P_DeBERTa^(i) || P_T5^(i) || P_ELECTRA^(i)]  in R^{1 x 4C}   (Eq. 10-11)
    D_meta = {(S_i, y_i)}_{i=1..N}
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def build_stacking_matrix(probs: Dict[str, np.ndarray], order: Sequence[str]) -> np.ndarray:
    """Horizontally concatenate per-model (N, C) probability matrices in ``order``."""
    mats: List[np.ndarray] = []
    n = None
    for name in order:
        if name not in probs:
            raise KeyError(f"Missing probabilities for base model {name!r}")
        p = np.asarray(probs[name], dtype=np.float32)
        if n is None:
            n = p.shape[0]
        elif p.shape[0] != n:
            raise ValueError(f"Row mismatch for {name}: {p.shape[0]} != {n}")
        if not np.allclose(p.sum(1), 1.0, atol=1e-3):
            raise ValueError(f"Rows of {name} are not probability distributions")
        mats.append(p)
    return np.concatenate(mats, axis=1)


def split_stacking_matrix(S: np.ndarray, num_models: int) -> np.ndarray:
    """(N, M*C) -> (N, M, C)."""
    N, D = S.shape
    if D % num_models:
        raise ValueError("Stacking width not divisible by number of models")
    return S.reshape(N, num_models, D // num_models)
