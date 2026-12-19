"""Self-attention layer for importance learning across base models (Sec. 3.6.3).

Implements Eqs. (16)-(20) with multiple heads:

    Q = H W_Q,  K = H W_K,  V = H W_V                       (16), (17)
    A = softmax( Q K^T / sqrt(d_a)  +  B_conf )              (18), A in R^{M x M}  (19)
    O = A V                                                  (20)

``B_conf[r, s] = lambda * log(gamma_s)`` is the optional confidence bias: column s of the
score matrix is shifted by the log-confidence of base model s, so low-confidence models
receive less attention from every other model unless the content evidence outweighs it.
``lambda`` is learned (initialised to 1). With ``gamma`` omitted this reduces exactly to
standard scaled dot-product attention.

Rows / columns of A correspond to base models in :data:`reqstack.models.base.MODEL_ORDER`
(BERT, DeBERTa, T5, ELECTRA) - see Table 5 for interpretation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class ConfidenceAwareSelfAttention(nn.Module):
    def __init__(self, d_model: int, d_attn: int, num_heads: int = 4, dropout: float = 0.1, learn_lambda: bool = True) -> None:
        super().__init__()
        if d_attn % num_heads:
            raise ValueError("d_attn must be divisible by num_heads")
        self.h = num_heads
        self.dk = d_attn // num_heads
        self.W_Q = nn.Linear(d_model, d_attn, bias=False)
        self.W_K = nn.Linear(d_model, d_attn, bias=False)
        self.W_V = nn.Linear(d_model, d_attn, bias=False)
        self.W_O = nn.Linear(d_attn, d_model)
        self.drop = nn.Dropout(dropout)
        self.log_lambda = nn.Parameter(torch.zeros(1), requires_grad=learn_lambda)

    def forward(self, H: torch.Tensor, gamma: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """H: (B, M, d_model); gamma: (B, M) in (0,1) or None.

        Returns O: (B, M, d_model) and A: (B, heads, M, M).
        """
        B, M, _ = H.shape
        def split(x):
            return x.view(B, M, self.h, self.dk).transpose(1, 2)  # (B, h, M, dk)

        Q, K, V = split(self.W_Q(H)), split(self.W_K(H)), split(self.W_V(H))
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)  # (B, h, M, M)
        if gamma is not None:
            lam = self.log_lambda.exp()
            scores = scores + lam * torch.log(gamma.clamp_min(1e-6))[:, None, None, :]
        A = torch.softmax(scores, dim=-1)
        O = self.drop(A) @ V  # (B, h, M, dk)
        O = O.transpose(1, 2).reshape(B, M, self.h * self.dk)
        return self.W_O(O), A
