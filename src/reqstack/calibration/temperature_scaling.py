"""Temperature scaling (Guo et al., 2017) - Sec. 3.6.7, Eq. (29).

    P_T = softmax(z / T),  T > 0

T is chosen to minimise the negative log-likelihood on the *validation* set; the test
set is never used. Because dividing all logits by the same positive constant preserves
their order, accuracy and the arg-max prediction are unchanged - only confidence moves.

The optimisation is done over log T (so T stays positive) with L-BFGS, falling back to a
grid search if L-BFGS does not converge.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def _nll(logits: torch.Tensor, labels: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(logits / T, labels)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200, grid: Optional[np.ndarray] = None) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _nll(z, y, log_t.exp())
        loss.backward()
        return loss

    try:
        opt.step(closure)
        T = float(log_t.exp().item())
        if not np.isfinite(T) or T <= 0:
            raise RuntimeError
    except Exception:
        T = None
    # Grid search safety net / sanity check
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    with torch.no_grad():
        nlls = [float(_nll(z, y, torch.tensor(t, dtype=torch.float64))) for t in grid]
    T_grid = float(grid[int(np.argmin(nlls))])
    if T is None:
        return T_grid
    with torch.no_grad():
        if float(_nll(z, y, torch.tensor(T_grid, dtype=torch.float64))) < float(_nll(z, y, torch.tensor(T, dtype=torch.float64))):
            return T_grid
    return T


class TemperatureScaler:
    """Fit on validation logits, apply to any logits / probabilities."""

    def __init__(self) -> None:
        self.T: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "TemperatureScaler":
        self.T = fit_temperature(val_logits, val_labels)
        return self

    def fit_from_probs(self, val_probs: np.ndarray, val_labels: np.ndarray) -> "TemperatureScaler":
        """For models whose raw logits were not stored: log-probabilities are valid logits."""
        return self.fit(np.log(np.clip(val_probs, 1e-12, 1.0)), val_labels)

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        z = logits / self.T
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def transform_probs(self, probs: np.ndarray) -> np.ndarray:
        return self.transform_logits(np.log(np.clip(probs, 1e-12, 1.0)))
