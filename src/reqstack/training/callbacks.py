"""Validation-based checkpointing and early stopping (Table 7, "Checkpoint Criterion")."""

from __future__ import annotations

import copy
from typing import Optional

import torch.nn as nn


class EarlyStopping:
    """Track the best validation score, keep a CPU copy of the best weights, stop on plateau.

    ``mode="max"`` for macro-F1 (paper default), ``mode="min"`` for validation loss.
    """

    def __init__(self, patience: int = 3, mode: str = "max", min_delta: float = 1e-4) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.best_epoch: int = -1
        self.bad_epochs = 0
        self.best_state: Optional[dict] = None

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        """Returns True if training should stop."""
        if self._improved(value):
            self.best = value
            self.best_epoch = epoch
            self.bad_epochs = 0
            self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(copy.deepcopy(self.best_state))
