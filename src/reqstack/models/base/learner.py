"""Abstract level-0 learner.

Every base learner exposes the same contract so that the trainer, the out-of-fold
stacking code and the predictor are model-agnostic:

* ``forward(batch) -> (loss | None, logits)`` where ``logits`` has shape ``(B, C)``.
* ``make_dataset(texts, labels)`` builds a tokenised torch dataset (Fig. 1, stages 4-6).
* ``save(dir)`` / ``load(dir)`` round-trip model + tokenizer + metadata.

Softmax over ``logits`` yields the probability vector P_m^(i) of Eqs. (6)-(9).
"""

from __future__ import annotations

import json
from abc import abstractmethod
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn


class BaseLearner(nn.Module):
    kind: str = "base"

    def __init__(self, name: str, tokenizer, num_labels: int, max_length: int = 128) -> None:
        super().__init__()
        self.name = name
        self.tokenizer = tokenizer
        self.num_labels = num_labels
        self.max_length = max_length
        self.class_weights: Optional[torch.Tensor] = None
        self.label_smoothing: float = 0.0

    def set_loss_options(self, class_weights: Optional[Sequence[float]] = None, label_smoothing: float = 0.0) -> None:
        self.class_weights = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float)
        self.label_smoothing = label_smoothing

    def ce_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Categorical cross-entropy, Eqs. (3)-(4)."""
        w = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return nn.functional.cross_entropy(logits, labels, weight=w, label_smoothing=self.label_smoothing)

    @abstractmethod
    def forward(self, batch: dict) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        ...

    @abstractmethod
    def make_dataset(self, texts: Sequence[str], labels: Optional[Sequence[int]] = None):
        ...

    # ---------------------------------------------------------------- persistence
    def _meta(self) -> dict:
        return {"name": self.name, "kind": self.kind, "num_labels": self.num_labels, "max_length": self.max_length}

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._save_backbone(out)
        self.tokenizer.save_pretrained(out)
        with open(out / "reqstack_learner.json", "w") as f:
            json.dump(self._meta(), f, indent=2)

    @abstractmethod
    def _save_backbone(self, out: Path) -> None:
        ...
