"""Hybrid meta-model (level-1 learner) - Sec. 3.6, Fig. 3 step 7.

Forward pass for instance i (M base models, C classes; M=4, C=8 in the paper):

    S_i  in R^{M x C}           reshaped stacking vector, Eqs. (10)-(11)          3.6.1
    kappa_i = conf(S_i)         per-model confidence features                     (confidence-aware)
    H_i = phi(S_i W_D + b_D)    row-wise dense transformation, Eqs. (14)-(15)     3.6.2
          + E_model + E_conf(kappa_i)
    O_i, A_i = SelfAttn(H_i, gamma_i)                       Eqs. (16)-(20)        3.6.3
    O_i <- LayerNorm(H_i + O_i)  (residual, optional)
    g_i = Flatten(O_i) in R^{1 x M d}                       Eq. (21)              3.6.3.2
    g~_i = Dropout(g_i, rho)                                Eq. (23)              3.6.4
    Z_i = FC(g~_i)                                          Eq. (24)              3.6.5
    P_meta = Softmax(Z_i / T)                               Eqs. (25), (29)       3.6.5 / 3.6.7
    y^_i = argmax_j P_meta,j ;  Conf_i = max_j P_meta,j     Eqs. (27), (28)       3.6.6

``T`` is a non-trainable buffer fitted post-hoc on the validation set by
:class:`reqstack.calibration.TemperatureScaler` (T=1 during training).

Ablation switches (Table 12): ``use_attention=False`` removes the self-attention block
(the flattened dense features go straight to the classifier); ``use_confidence=False``
removes the confidence embedding and attention bias.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from reqstack.models.meta.attention import ConfidenceAwareSelfAttention
from reqstack.models.meta.confidence import FEATURES, ConfidenceEncoder, confidence_features

_ACT = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}


@dataclass
class MetaModelConfig:
    num_models: int = 4
    num_classes: int = 8
    d_f: int = 64                    # dense feature dimensionality (Eq. 15)
    d_attn: int = 64                 # attention dimensionality d_a (Eq. 18)
    num_heads: int = 4
    activation: str = "gelu"         # phi in Eq. (14)
    dropout: float = 0.3             # rho in Eq. (23)
    attn_dropout: float = 0.1
    fc_hidden: List[int] = field(default_factory=lambda: [128, 64])
    use_attention: bool = True
    use_confidence: bool = True
    confidence_features: Tuple[str, ...] = FEATURES
    use_model_embedding: bool = True
    residual: bool = True
    layer_norm: bool = True
    model_names: Optional[List[str]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence_features"] = list(self.confidence_features)
        return d


class HybridMetaModel(nn.Module):
    def __init__(self, config: MetaModelConfig) -> None:
        super().__init__()
        self.config = cfg = config
        M, C = cfg.num_models, cfg.num_classes
        act = _ACT[cfg.activation]

        # 3.6.2 Dense feature transformation (shared across rows = row-wise W_D, b_D)
        self.dense = nn.Sequential(nn.Linear(C, cfg.d_f), act())
        self.model_emb = nn.Parameter(torch.zeros(M, cfg.d_f)) if cfg.use_model_embedding else None
        if self.model_emb is not None:
            nn.init.normal_(self.model_emb, std=0.02)

        # Confidence-aware fusion
        self.conf_enc = ConfidenceEncoder(len(cfg.confidence_features), cfg.d_f) if cfg.use_confidence else None

        # 3.6.3 Self-attention for importance learning
        self.attn = (
            ConfidenceAwareSelfAttention(cfg.d_f, cfg.d_attn, cfg.num_heads, cfg.attn_dropout)
            if cfg.use_attention else None
        )
        self.norm = nn.LayerNorm(cfg.d_f) if (cfg.layer_norm and cfg.use_attention) else nn.Identity()

        # 3.6.4 Dropout + 3.6.5 fully connected layers -> logits
        layers: List[nn.Module] = [nn.Dropout(cfg.dropout)]
        d_in = M * cfg.d_f
        for h in cfg.fc_hidden:
            layers += [nn.Linear(d_in, h), act(), nn.Dropout(cfg.dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, C))
        self.classifier = nn.Sequential(*layers)

        # 3.6.7 Temperature (fitted post-hoc, not trained)
        self.register_buffer("temperature", torch.ones(1))

    # ------------------------------------------------------------------ forward
    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        M, C = self.config.num_models, self.config.num_classes
        if x.dim() == 2:
            if x.size(1) != M * C:
                raise ValueError(f"Expected stacking vector of size {M * C}, got {x.size(1)}")
            return x.view(-1, M, C)
        return x

    def forward(self, x: torch.Tensor, return_details: bool = False) -> Dict[str, torch.Tensor] | torch.Tensor:
        """x: (B, M*C) concatenated base probabilities (Eq. 10) or (B, M, C).

        Returns calibrated logits Z/T, or a dict with logits, probs, attention, gates, fusion vector.
        """
        S = self._reshape(x)
        H = self.dense(S)                                        # Eq. (14)
        if self.model_emb is not None:
            H = H + self.model_emb.unsqueeze(0)
        gamma = None
        if self.conf_enc is not None:
            kappa = confidence_features(S, self.config.confidence_features)
            e_conf, gamma = self.conf_enc(kappa)
            H = H + e_conf

        A = None
        if self.attn is not None:
            O, A = self.attn(H, gamma)                           # Eqs. (16)-(20)
            O = self.norm(H + O) if self.config.residual else self.norm(O)
        else:
            O = H
        g = O.flatten(start_dim=1)                               # Eq. (21)
        Z = self.classifier(g)                                   # Eqs. (23)-(24)
        Z = Z / self.temperature                                 # Eq. (29)
        if not return_details:
            return Z
        P = torch.softmax(Z, dim=-1)                             # Eq. (25)
        out = {"logits": Z, "probs": P, "fusion": g, "confidence": P.max(-1).values, "pred": P.argmax(-1)}
        if A is not None:
            out["attention"] = A.mean(1)                          # (B, M, M), averaged over heads
            out["attention_heads"] = A
        if gamma is not None:
            out["gates"] = gamma
        return out

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self.forward(x), dim=-1)

    def set_temperature(self, T: float) -> None:
        self.temperature.fill_(float(T))

    # -------------------------------------------------------------- persistence
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "meta_model.pt")
        (out / "meta_config.json").write_text(json.dumps(self.config.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "HybridMetaModel":
        path = Path(path)
        cfg_d = json.loads((path / "meta_config.json").read_text())
        cfg_d["confidence_features"] = tuple(cfg_d.get("confidence_features", FEATURES))
        model = cls(MetaModelConfig(**cfg_d))
        model.load_state_dict(torch.load(path / "meta_model.pt", map_location=map_location))
        return model.eval()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_meta_model(cfg: dict, num_models: int, num_classes: int, model_names: Optional[Sequence[str]] = None) -> HybridMetaModel:
    """Instantiate from the ``meta`` section of a YAML config."""
    allowed = set(MetaModelConfig.__dataclass_fields__)
    kwargs = {k: v for k, v in dict(cfg).items() if k in allowed}
    if "confidence_features" in kwargs:
        kwargs["confidence_features"] = tuple(kwargs["confidence_features"])
    kwargs.update(num_models=num_models, num_classes=num_classes, model_names=list(model_names) if model_names else None)
    return HybridMetaModel(MetaModelConfig(**kwargs))
