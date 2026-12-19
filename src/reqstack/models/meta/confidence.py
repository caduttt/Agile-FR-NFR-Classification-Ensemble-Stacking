"""Confidence features of each base learner and the confidence gate.

For base model m and instance i with probability vector p = P_m^(i) in R^C:

    max-prob   kappa_1 = max_j p_j                         (the model's own Conf, cf. Eq. 28)
    margin     kappa_2 = p_(1) - p_(2)                     (top-1 minus top-2)
    certainty  kappa_3 = 1 - H(p) / log C                  (normalised negative entropy)

The gate gamma_m = sigmoid(MLP(kappa_m)) in (0, 1) is a learned, instance-specific
reliability score. It is used in two places (see :mod:`attention`):

* as an additive confidence embedding to the dense representation H_m, and
* as a key-side log-bias on the attention scores, so that every query attends more to
  base models that are confident on *this* requirement - the "confidence-aware
  intelligent fusion" contribution of the paper.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

FEATURES = ("max", "margin", "certainty")


def confidence_features(S: torch.Tensor, which: Sequence[str] = FEATURES, eps: float = 1e-8) -> torch.Tensor:
    """S: (B, M, C) probabilities -> (B, M, K) confidence features."""
    C = S.size(-1)
    feats = []
    top2 = torch.topk(S, k=min(2, C), dim=-1).values
    for f in which:
        if f == "max":
            feats.append(top2[..., 0])
        elif f == "margin":
            feats.append(top2[..., 0] - (top2[..., 1] if C > 1 else 0.0))
        elif f == "certainty":
            ent = -(S.clamp_min(eps) * S.clamp_min(eps).log()).sum(-1)
            feats.append(1.0 - ent / math.log(C))
        else:
            raise ValueError(f"unknown confidence feature {f}")
    return torch.stack(feats, dim=-1)


class ConfidenceEncoder(nn.Module):
    """Maps confidence features to (i) an embedding added to H and (ii) a scalar gate."""

    def __init__(self, n_features: int, d_model: int, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, d_model), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # Initialise so that the gate starts close to the raw max-probability ordering.
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, kappa: torch.Tensor):
        return self.embed(kappa), torch.sigmoid(self.gate(kappa)).squeeze(-1)
